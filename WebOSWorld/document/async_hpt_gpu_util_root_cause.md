# Async HPT GPU Util Root Cause Notes

이 문서는 `tau_star_457` 기반 fully async HPT run의 낮은 GPU util 원인 분석 전용 메모리입니다.

목적은 두 가지입니다.

1. 이미 반박된 가설을 다시 반복하지 않기
2. `관측 사실`, `해석`, `미확정`, `다음 측정`을 분리해서 엉킨 분석을 막기

## 1. 절대 다시 혼동하지 말 것

### A. `active_tasks_size > 0` != 실제 GPU generation 개수 > 0

- `fully_async_rollouter.py`의 active task는 prompt group 단위입니다.
- 각 active task 내부는 `rollout.n=8` trajectory를 `asyncio.gather(...)`로 끝까지 기다립니다.
- 따라서 group 내부 trajectory가 `tool/action`, `screenshot`, `prompt rebuild`, `parse error retry`, `next turn 준비` 상태여도 active slot은 계속 점유됩니다.

즉 `active_tasks_size=12`는 “GPU generation 12개가 돌고 있다”는 뜻이 아닙니다.

### B. agent loop의 `generating state` != GPU kernel이 도는 시간

WebOSGym agent loop에서 generate 직전 경로:

```text
_handle_generating_state()
  -> _build_web_osgym_generation_inputs()
  -> _build_server_prompt_ids()
  -> apply_chat_template()
  -> processor(...)
  -> server_manager.generate()
  -> SGLangHttpServer.generate()
  -> tokenizer_manager.generate_request(...)
  -> _wait_one_response(...)
```

따라서 상위 코드에서 “generate 중”이어도 실제 GPU kernel은 아직 안 돌 수 있습니다.

### C. `Ray task state=RUNNING` != GPU에서 실제 계산 중

Ray state에서 `SGLangHttpServer.generate` task가 `RUNNING`이어도, 그 task는

- tokenizer / multimodal preprocessing
- scheduler queue 대기
- `model_update_lock`
- `is_pause_cond`
- `_wait_one_response(...)`

같은 내부 대기 상태일 수 있습니다.

## 2. 현재까지 확정된 사실

### Fact 0. 현재 run은 “느린 평균 처리”가 아니라 “매우 긴 drain 구간”에 들어가 있다

nohup log 기준 최신 trainer 진척:

- 마지막 `global_steps` 로그: `2026-06-19 16:59:24.294`, `global_steps: 6`
- 마지막 `WebOsGymTool[ServerPayload]` 로그: `2026-06-19 17:46:40`

즉 적어도

```text
2026-06-19 16:59:24
-> 2026-06-19 17:46:40
```

사이 `2835.706초` (`47분 15.706초`) 동안 새 trainer step은 없었는데, rollout 쪽 action drain은 계속 진행되었습니다.

이건 “평균적으로 조금 느리다”가 아니라, **현재 run이 step 6 이후 매우 긴 rollout drain / queue starvation 구간에 갇혀 있다**는 뜻입니다.

### Fact 0a. step 6 직후의 정지는 단순 queue starvation 이전에 `parameter sync path` 정체와 맞물린다

`FullyAsyncTrainer.fit_step()`의 순서는 아래입니다.

```text
...
_fit_update_actor()
_fit_update_local_step()
await _fit_update_weights()
_fit_dump_data()
```

그리고 `_fit_update_local_step()`는 먼저 아래 로그를 찍고, 그 다음에 `local_trigger_step`/`current_param_version`을 갱신합니다.

현재 로그에서는:

- `2026-06-19 16:59:24.294`
  - `[FullyAsyncTrainer] global_steps: 6 local_trigger_step: 2 trigger_parameter_sync_step: 2`
- 직후
  - `Dropped infra-aborted sample group ...`

가 나오는데, 그 다음에 normally 따라와야 하는

- `[FullyAsyncTrainer] _fit_update_weights, timing_s/param_sync: ...`
- `[FullyAsyncRollouter][Public][reset_staleness] ...`

가 더 이상 나오지 않습니다.

즉 현재 run은 **step 6 이후 `await _fit_update_weights()` 내부 또는 그 직후에서 멈춘 상태**와 가장 잘 맞습니다.

### Fact 1. screenshot 1초 floor는 존재한다

파일:
- `surfgym/packages/surfgym-runtime/src/surfgym_runtime/wavepool/instance/service.py`

핵심:

```python
async def _screenshot_state(...):
    await asyncio.sleep(1)
```

즉 WebOSGym action response에는 screenshot이 항상 붙고, screenshot 전에는 1초 hard floor가 있습니다.

### Fact 2. 하지만 screenshot 1초 floor만으로 현재 util 수준을 설명할 수는 없다

완료 dump 563개 기준:

- `executed_action_count`: mean `11.5`, p90 `22`, p95 `24`

이 말은 sample당 screenshot hard floor 하한이 평균 `11.5초`라는 뜻입니다.
8-clone prompt group 기준 평균 최소 `92초`입니다.

하지만 실제 prompt group walltime은 이보다 훨씬 큽니다. 따라서 1초 floor는 **확정된 손실**이지만 **단독 root cause**는 아닙니다.

### Fact 3. 현재 run의 rollout util 저하는 “대부분의 초에 GPU 1개만 일한다”는 형태다

2026-06-19 live 30초 샘플:

- rollout GPU 4개 중 대부분의 초에 `1개만 90~100% 근처`
- 나머지 `3개는 0%`
- 같은 30초 동안 `ServerPayload` 증가 총합 `10`, 평균 `0.33/s`
- `26/30초`는 `ServerPayload` 증가가 `0`

해석:

- 이 구간은 “모든 trajectory가 action 후 screenshot 1초 sleep 반복”이라기보다,
- **동시에 실제로 GPU generation에 들어간 요청 수가 매우 적은 상태**에 가깝습니다.

### Fact 4. 장문 generation은 실제로 심하다

trajectory dump 7301 assistant turn 기준:

- `prompt_token_count`: mean `2349.8`, p95 `2507`, max `2794`
- `response_token_count`: mean `467.7`, p95 `892`, max `8192`

sample 기준:

- 총 generated tokens: mean `5503`, p90 `12357`, p95 `14076`, max `20329`

해석:

- 입력 텍스트 길이보다, **assistant output이 길게 늘어지는 것**이 더 직접적인 비용입니다.
- `max_assistant_response_tokens=8192`를 실제로 꽉 채우는 turn도 존재합니다.

### Fact 5. 현재는 “generate 호출이 없다”가 아니라 “generate 호출 내부에서 많이 기다린다”가 더 정확하다

Ray state live snapshot:

- `SGLangHttpServer.generate` RUNNING task 총 `45`
- 서버별 RUNNING task:
  - `sglang_server_2_0`: `15`
  - `sglang_server_1_0`: `10`
  - `sglang_server_3_0`: `11`
  - `sglang_server_0_0`: `9`

그런데 같은 시점의 `nvidia-smi`/`pmon` 관측에서는 rollout GPU 대부분이 0%였습니다.

결론:

- `generate` task는 이미 4개 서버에 많이 걸려 있다.
- 그런데 GPU util은 안 뜬다.
- 즉 병목은 “load balancer가 아예 분산을 못 한다”보다,
  **`SGLangHttpServer.generate` 내부에서 실제 GPU kernel 이전 대기가 길다**는 쪽이 더 강합니다.

### Fact 6. current run에서는 SGLang 서버가 실제로 pause/drain 상태에 들어간 흔적이 있다

2026-06-19 17:40:36경 live actor introspection에서 4개 서버 모두:

- `tokenizer_manager.is_pause == true`
- `rid_to_state_len`이 `44 ~ 69`

을 보였습니다.

이 상태에서 같은 시각 GPU는 일부 scheduler만 바쁘고 일부는 0이었습니다.

이는 다음 그림과 맞습니다.

```text
pause_generation 진입
-> 새 generate는 is_pause_cond 앞에서 대기
-> 기존 in-flight request만 drain
-> 일부 GPU만 잔여 request 처리
-> trainer는 새 prompt group completion을 못 받아 대기
```

주의:

- 이후 `2026-06-19 17:44` 재질의에서는 일부 서버가 `is_pause=false`로 응답했고,
- 일부 서버는 3초 admin RPC에도 응답하지 못했습니다.

즉 pause는 짧게 on/off 되는 수준이 아니라, **서버별로 고르지 않게 오래 끌리는 drain regime**로 보는 것이 더 정확합니다.

### Fact 6a. 현재 effective checkpoint backend는 실제로 `nccl`이다

run config dump:

```text
'checkpoint_engine': {
  '_target_': 'verl.workers.config.CheckpointEngineConfig',
  'backend': 'nccl',
  ...
}
```

따라서 현재 run의 실제 sync path는 `naive` direct update가 아니라,

```text
CheckpointEngineManager.update_weights()
-> replicas.abort_all_requests()
-> sleep replicas / build process group
-> CheckpointEngineWorker.update_weights()
-> replicas.resume_generation()
```

입니다.

실제 Ray task history에서도 아래가 `FINISHED`로 관측되었습니다.

- `SGLangHttpServer.abort_all_requests`
- `CheckpointEngineWorker.update_weights`
- `SGLangHttpServer.resume_generation`
- `FullyAsyncRollouter.reset_staleness`

즉 **abort/resume 기반 sync path 자체는 현재 run에서 실제로 사용되고 있습니다.**

### Fact 6b. long sync stall의 가장 강한 코드 원인은 `pause_generation()`의 reader-lock drain semantics다

SGLang tokenizer manager:

```python
async def generate_request(...):
    async with self.model_update_lock.reader_lock:
        async for response in self._wait_one_response(...):
            yield response
```

즉 generate request는 request lifetime 전체 동안 `reader_lock`을 잡습니다.

그리고 pause path:

```python
async def pause_generation(mode=\"abort\"):
    self.is_pause = True
    while True:
        self.abort_request(abort_all=True)
        is_locked = await self.model_update_lock.is_locked()
        if not is_locked:
            break
        await asyncio.sleep(1.0)
```

따라서 sync 시점에는:

```text
새 generate admission 차단
-> 기존 request들 abort 시도
-> reader_lock가 완전히 빠질 때까지 pause_generation이 반환하지 않음
```

이 구조입니다.

여기서 request가

- 장문 generation
- multimodal preprocessing
- scheduler / wait_one_response 내부 대기

중 하나로 길어지면, sync path 자체가 **stop-the-world drain**이 됩니다.

### Fact 6c. 현재 장기 stall의 가장 강한 해석은 “step 6 sync가 매우 비싸게 열렸고, 그 이후 rollouter는 drain만 계속한다”이다

현재까지의 증거를 합치면:

```text
step 6 도달
-> local_trigger_step == 2 이므로 sync 진입
-> 직후 infra-aborted sample group 발생
-> 이후 _fit_update_weights completion log 없음
-> 이후 reset_staleness 없음
-> 이후 47분+ 동안 action drain만 계속
-> active_tasks_size는 12로 유지
-> mq_queue_size는 0
-> completed_samples는 매우 천천히 증가
```

즉 “trainer가 다음 batch를 빨리 못 모은다”는 현상보다 더 앞단에서,
**step 6 sync 자체가 매우 비싸거나 사실상 hang에 가까운 drain regime를 만들었다**는 해석이 더 강합니다.

### Fact 7. actor 관리 RPC 자체가 자주 늦다

`SGLangHttpServer.__ray_call__`로 내부 상태를 보려 할 때:

- 어떤 서버는 몇 초 안에 응답
- 어떤 서버는 `3~5초 timeout`
- 어떤 시도는 전체 샘플링 루프 자체가 오래 멈춤

이건 부수 현상이 아니라, **SGLang actor event loop가 관리 RPC를 가볍게 처리할 여유가 없을 정도로 generate coroutine / 내부 대기 상태에 묶여 있다**는 증거입니다.

중요한 점은 이것이 곧바로 “GPU 계산이 많다”는 뜻은 아니라는 것입니다. 오히려 현재는

```text
Ray actor 입장: generate task 다수 RUNNING
GPU 입장: 일부 scheduler만 순간적으로 바쁨
```

이므로, actor 내부 비-GPU 대기 구간이 상당하다고 보는 편이 맞습니다.

## 3. 반박되었거나 과대평가하면 안 되는 가설

### Rejected 1. “screenshot 1초 sleep 하나가 전부다”

아님.

- 확정 비용인 건 맞음
- 하지만 현재 30초 샘플에서 `ServerPayload`가 거의 없는데도 GPU 한 개가 바쁨
- 즉 지금의 util 저하는 screenshot만으로 설명되지 않음

### Rejected 2. “sticky session 때문에 특정 GPU 하나에 영구적으로 박혔다”

현재 증거만으로는 주원인 아님.

- live 샘플에서 active GPU가 고정 1개가 아니라 바뀌어 다님
- Ray state에서는 4개 서버 모두 `RUNNING generate`가 존재함

sticky/session mapping은 더 볼 수 있지만, 현재는 **주원인으로 단정 금지**

### Rejected 4. “지금 util 저하는 그냥 trajectory-level scheduling만의 문제다”

과소설명입니다.

trajectory-level scheduling / prompt-group barrier는 분명 증폭 요인입니다. 하지만 current run에서 확인된 더 직접적인 현상은:

- step 6 이후 `47분+` 동안 trainer step 정지
- 같은 동안 action drain 지속
- 같은 동안 `SGLangHttpServer.generate` RUNNING 다수
- 같은 동안 일부 서버 `is_pause=true`
- 같은 동안 rollout GPU는 일부 scheduler만 활성
- same step 6 직후 sync completion log 실종

입니다.

즉 현재 run의 병목은 최소한 아래 둘의 결합입니다.

```text
1. sync 시 abort_all -> pause_generation(reader-lock drain) 경로가 stop-the-world stall을 만든다
2. 그 위에 prompt-group / long-tail / long-generation / screenshot floor가 drain 시간을 더 늘린다
```

따라서 “trajectory scheduling만 고치면 된다”는 해석은 금지합니다.

### Rejected 5. “현재 장기 stall은 단순히 action/screenshot이 느려서 생긴 것이다”

아님.

action/screenshot은 확실한 비용이지만, step 6 직후에

- sync completion log가 사라지고
- infra-abort가 즉시 찍히고
- SGLang pause 흔적이 관측되고
- trainer step이 47분 넘게 멈춘

상황은 action latency 하나로 설명되지 않습니다.

### Rejected 3. “active trajectory가 많으니 몇 개 GPU는 항상 generate 중일 것이다”

아님.

- active trajectory 수와 실제 GPU generation 수는 다른 상태 변수다.
- prompt-group gather 구조 때문에, nominal trajectory 수가 많아도 실제 independent generation wave 수는 적을 수 있다.

## 4. 현재 가장 강한 설명

현 시점 최강 설명은 아래입니다.

```text
step 6 이후 trainer는 새 batch를 거의 못 받음
-> rollout side는 기존 group/trajectory drain만 계속함
-> SGLang 서버에는 generate task가 많이 RUNNING으로 남아 있음
-> 일부 시점에는 tokenizer_manager.is_pause=true 로 새 generate admission 자체가 막힘
-> admission이 풀려도 actor 내부 MM/preprocess/wait 구간이 길어 GPU kernel 진입이 성기다
-> 결과적으로 실제 scheduler compute는 일부 GPU에만 간헐적으로 나타남
-> prompt-group long-tail, 장문 generation, screenshot 1초 floor가 이 drain 길이를 더 늘린다
```

핵심은 이것입니다.

**현재 run의 직접 병목은 “GPU capacity 부족”이 아니라, `SGLang admission/actor-internal wait/drain`과 `long-lived rollout trajectories`가 겹쳐 새 generation 공급이 오랫동안 회복되지 않는다는 점**입니다.

## 4a. 현재 가장 강한 코드 레벨 원인

현재 가장 강한 코드 원인은 아래 3개가 **연쇄적으로 결합**된 것입니다.

### Root Cause A. sync path가 `abort_all_requests -> pause_generation(reader-lock drain)`에 의존한다

현재 effective backend는 `nccl`이고, sync path는 실제로:

```text
CheckpointEngineManager.update_weights()
-> replicas.abort_all_requests()
-> CheckpointEngineWorker.update_weights()
-> replicas.resume_generation()
-> rollouter.reset_staleness()
```

를 탑니다.

SGLang 쪽에서는:

```python
async def abort_all_requests(self):
    await self.tokenizer_manager.pause_generation(PauseGenerationReqInput(mode="abort"))
```

즉 trainer sync는 **SGLang pause_generation이 끝나야만** 다음 단계로 넘어갑니다.

### Root Cause B. 그런데 `pause_generation()`이 기다리는 조건이 “실제 GPU 실행 종료”가 아니라 “reader_lock 완전 해제”다

SGLang tokenizer manager:

```python
async def generate_request(...):
    async with self.is_pause_cond:
        await self.is_pause_cond.wait_for(lambda: not self.is_pause)

    async with self.model_update_lock.reader_lock:
        await self._validate_and_resolve_lora(obj)
        tokenized_obj = await self._tokenize_one_request(obj)
        self._send_one_request(tokenized_obj)
        async for response in self._wait_one_response(...):
            yield response
```

그리고 pause path:

```python
async def pause_generation(mode="abort"):
    self.is_pause = True
    while True:
        self.abort_request(abort_all=True)
        is_locked = await self.model_update_lock.is_locked()
        if not is_locked:
            break
        await asyncio.sleep(1.0)
```

즉 sync는 “GPU kernel이 끝났는지”를 기다리는 것이 아니라,
**request lifetime 전체를 감싸는 reader_lock이 모두 풀릴 때까지** 기다립니다.

### Root Cause C. reader_lock lifetime 안에 GPU 바깥의 느린 구간이 너무 많이 들어 있다

현재 reader_lock 안에는 아래가 모두 들어 있습니다.

```text
_validate_and_resolve_lora
_tokenize_one_request
  -> _tokenize_texts
  -> mm_receiver.recv_mm_data / mm_processor.process_mm_data_async
_send_one_request
_wait_one_response
  -> waiting queue 대기
  -> scheduler 응답 대기
  -> abort output 정리
  -> request logging / cleanup
```

즉 sync latency는 실제 model compute 시간이 아니라,

- multimodal preprocessing
- waiting queue
- output drain
- client-side cleanup

까지 포함한 **전체 request 잔여 lifetime**에 비례하게 됩니다.

이게 지금 live 관측과 정확히 맞습니다.

- Ray 상으로는 `SGLangHttpServer.generate`가 많이 RUNNING
- 그런데 GPU는 일부 scheduler만 짧게 바쁨
- 일부 서버는 `is_pause=true`
- trainer는 step 6 이후 sync completion log가 없음

즉 “RUNNING generate task가 많다”는 건 “GPU가 많이 돈다”가 아니라,
**reader_lock을 잡은 request들이 서버 내부 여러 단계에서 오래 남아 있다**는 뜻입니다.

## 4b. 왜 later step에서 더 심해지는가

later step일수록 request lifetime이 길어집니다.

이유:

1. accumulated screenshot/image 수 증가
2. assistant response length 증가
3. invalid action / retry loop 증가
4. long-tail prompt group 증가

그런데 sync는 `trigger_parameter_sync_step=2`로 꽤 자주 들어갑니다.

따라서 후반에는:

```text
더 긴 request lifetime
-> 더 오래 reader_lock 유지
-> pause_generation drain 시간 폭증
-> trainer sync stall
-> rollout은 남은 group drain만 계속
-> GPU util 전체 붕괴
```

가 됩니다.

이게 step 6 이후 `47분+` 정지와 맞는 가장 강한 설명입니다.

## 4c. 이 원인이 다른 가설보다 더 강한 이유

이 원인은 단순 현상 서술이 아니라, 아래를 동시에 설명합니다.

1. 왜 `generate task RUNNING`이 많은데 GPU util은 낮은가
2. 왜 sync 직후 `infra-abort`가 찍히는가
3. 왜 later sync에서 stall이 폭증하는가
4. 왜 action/screenshot이 계속되는데 trainer step은 안 늘어나는가

단일 가설로 이 4개를 동시에 설명하는 것은 현재 이 코드 경로가 가장 강합니다.

## 5. 아직 미확정인 것

아래는 아직 확정하지 않았으므로 단정 금지:

1. `SGLangHttpServer.generate` 내부 대기의 주된 위치가 정확히 어디인지
   - tokenizer
   - multimodal processor
   - scheduler queue
   - model update pause/lock
   - `_wait_one_response`

2. long generation 자체와 multimodal preprocessing 중 어느 쪽 비중이 더 큰지

3. prompt-group phase coupling과 SGLang 내부 대기 중 어느 쪽이 현재 window에서 더 지배적인지

4. `is_pause=true` 장기화의 직접 트리거가
   - step 6 parameter sync 이후 미복귀인지
   - pause는 풀렸지만 일부 actor만 별도 정체인지
   - admin RPC starvation 때문에 관측이 왜곡된 것인지
   를 더 직접적으로 가릴 필요가 있음

5. step 6 이후 현재 정확히 어느 sub-stage에서 trainer가 멈췄는지
   - `abort_all_requests`
   - `CheckpointEngineWorker.update_weights`
   - `resume_generation`
   - `rollouter.reset_staleness`
   중 어디인지 더 직접 계측할 필요가 있음

## 6a. 해결책

### Fix 1. 근본 수정: `reader_lock` 범위를 request lifetime 전체에서 빼라

현재 문제의 핵심은 `model_update_lock.reader_lock`이 너무 넓다는 점입니다.

지금:

```python
async with reader_lock:
    tokenize/mm preprocess
    send request
    wait response
```

제안:

```python
await _validate_and_resolve_lora(obj)
tokenized_obj = await _tokenize_one_request(obj)

async with self.is_pause_cond:
    await self.is_pause_cond.wait_for(lambda: not self.is_pause)

async with self.model_update_lock.reader_lock:
    self._send_one_request(tokenized_obj)

async for response in self._wait_one_response(...):
    yield response
```

핵심은:

- tokenization / multimodal preprocess는 lock 밖
- response wait / cleanup도 lock 밖
- lock은 request admission 직전의 아주 짧은 구간만 보호

이렇게 하면 sync가 더 이상
“남아 있는 모든 request의 전체 잔여 lifetime”
을 기다리지 않게 됩니다.

주의:

- preprocess 중 pause가 켜질 수 있으므로, `_send_one_request()` 직전 pause를 다시 확인해야 함
- 이미 preprocess는 끝났지만 pause 중이면 request를 보내지 말고 wait/retry 또는 local abort 처리 필요

이 수정이 가장 직접적으로 현재 stall 메커니즘을 끊습니다.

### Fix 2. 더 올바른 근본 수정: `pause_generation()`의 drain 조건을 `reader_lock` 대신 scheduler active request 기준으로 바꿔라

현재:

```python
is_locked = await self.model_update_lock.is_locked()
```

이건 “model execution이 끝났는가”의 잘못된 proxy입니다.

더 맞는 방식은:

- scheduler / engine 쪽 active prefill+decode request count
- 혹은 abort 완료 ack

를 직접 노출해서 그걸 기다리는 것입니다.

즉 sync가 기다려야 하는 것은

```text
request lifetime end
```

이 아니라

```text
old-weight model execution end
```

여야 합니다.

이게 설계적으로 가장 올바른 수정입니다.

### Fix 3. 낮은 위험도의 즉시 완화책: sync 빈도를 줄여라

현재 `trigger_parameter_sync_step=2`는 too aggressive 입니다.

이 구조에서는 sync 한 번이 stop-the-world drain이므로,
빈도가 높을수록 util이 붕괴합니다.

즉시 완화책:

- `async_training.trigger_parameter_sync_step`를 크게 올리기
  - 예: `8`, `16`
- 또는 request lifetime이 긴 WebOSGym/VLM run에서는 sync frequency를 별도 schedule로 완화

이건 근본 해결은 아니지만, 현재 run을 살리는 실용적 조치입니다.

### Fix 3a. repo-local 완화책: trainer에서 sync defer gate를 넣어라

현재 sync는 무조건 `local_trigger_step`만 보고 들어갑니다.

즉:

```python
self._fit_update_local_step()
await self._fit_update_weights()
```

이고, rollout 상태는 보지 않습니다.

repo-local 완화책으로는:

- `rollouter.get_statistics()`를 보고
- `active_tasks_size == max_concurrent_samples`
- `mq_queue_size == 0`
- `completed_samples` 증가가 매우 느린 구간

에서는 sync를 즉시 치지 않고 잠시 defer하는 gate를 둘 수 있습니다.

이건 근본 수정은 아니지만,

```text
가장 비싼 타이밍의 sync 진입
```

을 피할 수 있습니다.

주의:

- staleness bound를 같이 둬야 함
- 예: 최대 N step 또는 최대 T초 지연 후 강제 sync

즉 repo-local로는

```text
time-based / in-flight-aware sync deferral
```

이 가장 현실적인 완화책입니다.

### Fix 4. 즉시 완화책: request lifetime 자체를 줄여라

근본 원인이 reader-lock lifetime이라면, request lifetime을 줄이는 것도 바로 효과가 납니다.

우선순위:

1. `max_assistant_response_tokens` 축소
2. image span 축소
3. invalid-action retry 축소
4. screenshot 1초 floor 축소

이건 root fix는 아니지만, sync drain 시간을 직접 줄입니다.

### Fix 4a. repo-local 완화책: `free_cache_engine=False`

현재 run은 `free_cache_engine=True`입니다.

이 경우 nccl sync path에

- `sleep_replicas()`
- `wake_up_replicas()`

가 추가로 들어갑니다.

이건 현재 가장 본질적인 stall 원인은 아니지만, sync path의 부가 비용입니다.

따라서 immediate mitigation으로는:

```text
actor_rollout_ref.rollout.free_cache_engine=False
```

를 먼저 시험할 가치가 있습니다.

효과:

- sync path에서 memory release/resume 비용 제거
- pause/drain cost 자체는 안 사라지지만 전체 sync walltime은 줄 수 있음

즉 `free_cache_engine=False`는 **근본 수정은 아니지만 low-risk 보조 완화책**입니다.

### Fix 4b. `partial_rollout=True`는 보조책이지 근본 해결이 아니다

`partial_rollout=True`면
[FullyAsyncLLMServerManager.generate()](/NHNHOME/OSWorld/verl/experimental/fully_async_policy/agent_loop/agent_loop.py:37)
가 abort 후 generation을 이어붙일 수 있습니다.

하지만 이건

```text
abort 이후 sample drop 감소
```

에는 도움을 줘도,

```text
pause_generation()이 reader_lock drain을 기다리는 구조
```

자체는 바꾸지 않습니다.

따라서 `partial_rollout=True`는

- infra-aborted group 낭비 감소: 가능
- sync stall 근본 해결: 아님

으로 분류해야 합니다.

### Fix 5. 반드시 넣어야 하는 계측

현재 code-level root cause는 상당히 강하지만, 마지막 10%를 위해 아래는 넣는 게 맞습니다.

- trainer:
  - `param_sync_enter`
  - `abort_all_requests_enter/done`
  - `checkpoint_worker_update_enter/done`
  - `resume_generation_enter/done`
  - `reset_staleness_enter/done`

- SGLang:
  - `pause_generation_enter`
  - `pause_generation_loop_waiting`
  - `continue_generation_enter/done`
  - `generate_request_reader_lock_enter/exit`
  - `_tokenize_one_request_enter/done`
  - `_wait_one_response_enter/first_output/final_output`

이렇게 되면 다음 run에서는 sync stall이 정확히 어느 sub-stage에서 폭발하는지 바로 보입니다.

## 6. 다음 측정 원칙

다음부터는 아래 질문만 푼다.

### Q1. `generate` 호출 수가 아니라, 실제 GPU kernel까지 내려간 요청 수는 몇 개인가?

필요 계측:

- `server_manager.generate enter/exit`
- `SGLangHttpServer.generate enter`
- `tokenizer_generate_await_begin`
- `tokenizer_generate_await_waiting`
- `tokenizer_generate_await_done`

### Q2. generate 내부 대기 중 CPU/MM preprocessing 비중은 얼마인가?

필요 계측:

- `_build_web_osgym_generation_inputs`
- `_build_server_prompt_ids`
- `apply_chat_template`
- `processor(...)`

### Q3. long response가 실제로 replica occupancy를 얼마나 잡아먹는가?

필요 지표:

- per-turn `response_token_count`
- per-turn `rollout_remote_generate_ms`
- per-turn image count
- 서버별 RUNNING generate task 수
- 같은 초의 GPU util

## 7. 현재까지 유효했던 해석상 주의점

지금까지의 분석에서 특히 자주 헷갈렸던 지점은 아래입니다.

1. `active_tasks_size`를 GPU generation 개수처럼 읽기 쉽다
2. screenshot 1초 floor 하나로 전체 현상을 설명하고 싶어지기 쉽다
3. sticky/load balancer를 증거 없이 root cause로 크게 보고 싶어지기 쉽다
4. Ray `RUNNING` task를 GPU compute와 동일시하기 쉽다
5. 이미 약해진 가설을 다시 처음부터 반복하기 쉽다

## 8. 2026-06-20 addendum: current low-util symptom needs a narrower explanation

위의 `step 6 -> sync stall -> pause_generation(reader-lock drain)` 분석은 **해당 stall episode 자체**를 설명하는 데에는 여전히 강합니다. 다만 그것을 그대로 일반화해서

```text
"지금 보이는 rollout GPU util 0% 장기 구간 전체"
```

의 단일 설명으로 쓰면 과도합니다. 2026-06-20 기준으로는 아래 정정이 필요합니다.

### 8.1 Rejected. “FullyAsyncAgentLoopWorker actor가 사실상 직렬 처리라서 공급이 끊긴다”

이 가설은 `skd-cudnn` 환경에서 직접 반박했습니다.

- 환경: `skd-cudnn`
- Ray: `2.55.1`
- 실험: `@ray.remote` async actor 하나에 `await asyncio.sleep(2)` 메서드 4개를 동시에 호출
- 결과: 총 wall time 약 `2.12s`

즉 async Ray actor 자체가 “한 번에 하나씩만 처리돼서” rollout 공급을 직렬화한다는 해석은 현재 증거와 맞지 않습니다.

따라서 아래 경로:

```text
FullyAsyncRollouter
-> FullyAsyncAgentLoopManager.generate_sequences_single()
-> FullyAsyncAgentLoopWorker.generate_sequences_for_queue()
```

에서 **worker actor 기본 동시성 부족**을 주원인으로 두면 안 됩니다.

### 8.2 Rejected. “prompt-group barrier 하나만으로 현재의 긴 GPU 0% 구간이 설명된다”

이것도 과소설명입니다.

`rollout.n=8` group barrier와 `asyncio.gather(...)`는 분명히 실제 independent generation wave 수를 줄이는 증폭 요인입니다. 하지만 이것만으로는

```text
GPU util이 0%로 길게 지속되는 현상
```

을 충분히 설명하지 못합니다.

이유는 간단합니다.

- barrier 설명만 따르면, 각 prompt group 안에서 적어도 일부 trajectory는 종종 generate 중이어야 합니다.
- 그런데 실제 관측에서는 **rollout GPU 4개 전체가 동시에 0%로 오래 비는 window**가 반복됩니다.

즉 현재 util 붕괴는 barrier만의 문제가 아니라, **다음 generate 자체가 충분히 빨리/자주 공급되지 않는 상태**를 함께 설명해야 합니다.

### 8.3 low-util은 패턴별로 직접 원인을 분리해야 한다

2026-06-20 기준으로는 “낮은 util”을 하나의 문장으로 설명하면 계속 틀립니다. 먼저 관측 패턴을 나눠야 합니다.

#### Pattern A. rollout GPU 4개가 모두 0%로 길게 비는 window

이 패턴의 더 직접적인 원인은 아래 둘입니다.

1. **sync non-generation window**
2. **active trajectory들이 동시에 non-generate phase에 몰린 window**

1번은 현재 run에서 결코 작지 않습니다. `logs/nohup/hpt_tau_star_457.log` 기준 `timing_s/param_sync`는:

- `58.0s`
- `148.9s`
- `51.7s`
- `143.6s`
- `116.6s`
- `124.1s`
- ...
- min `24.2s`
- max `326.2s`

즉 현재 run에서:

```text
sleep
-> update
-> finalize
-> wake_up
-> resume
```

로 이어지는 sync 구간은 **수십 초 ~ 수백 초**이고, 이 구간은 rollout generate가 실제로 멈춰 있으므로 all-GPU 0% window의 직접 원인으로 충분합니다.

2번도 중요합니다. trajectory는 계속 generate만 하는 것이 아니라:

```text
짧은 generate burst
-> tool/action/screenshot
-> 다음 prompt 구성
-> 다시 짧은 generate
```

를 반복합니다. 비슷한 phase로 몰리면 active task 수가 많아도 **그 순간 live generate request 수는 0**일 수 있습니다.

#### Pattern B. rollout GPU 1개만 바쁘고 나머지 3개는 0%

이 패턴의 더 직접적인 원인은:

1. **generate request 공급이 sparse / bursty**
2. **그 sparse request 중 일부가 long generation으로 한 replica를 길게 점유**

즉 “한 GPU만 90~100% 근처로 오래 바쁘다”는 현상은 오히려

```text
tool-call 없는 장문 generation
```

같은 turn과 더 잘 맞습니다.

따라서 아래 두 문장은 다릅니다.

```text
all-GPU 0% long window
-> sync window 또는 all-non-generate phase

one-GPU busy / others 0%
-> sparse supply + long generation
```

이 둘을 섞어서 설명하면 원인을 계속 잘못 짚게 됩니다.

### 8.4 trajectory 질 저하는 공급 품질을 망치는 상위 원인이다

현재 더 직접적인 상위 문제는 **trajectory 질 자체가 낮아서, 모델이 좋은 다음 generate를 빠르게 이어가지 못하는 것**입니다.

대표 evidence:

- `logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260619_140504/step_24/`
- family: `spreadsheet_calculate_total_price_2_4___index_274`
- clone 8개 summary:
  - turns: `12, 20, 26, 30, 34, 42, 46, 50`
  - executed actions: `5 ~ 23`
  - reward: 8개 중 1개만 `1.0`, 나머지는 대부분 `0.0`

특히 아래 clone은 직접적인 반례입니다.

- `spreadsheet_calculate_total_price_2_4___index_274___1502342351`
- 같은 D3 근처를 `5`번 연속 클릭
- 그 뒤 `assistant_turn 6`에서 **tool call 없이 8192-token 장문 output**
- `stop_reason="length"`
- `termination_reason="system_stop"`
- reward `0.0`

즉 이 trajectory는:

```text
짧은 action -> 빠른 다음 generate -> 의미 있는 tool call
```

사이클로 가지 않고,

```text
반복 no-op action
-> 장문 ramble generation
-> system_stop
```

로 시간을 씁니다.

하지만 여기서도 표현을 정확히 해야 합니다.

- `tool-call 없는 장문 generation`은 **all-GPU 0%의 직접 원인**이 아닙니다.
- 오히려 그 순간에는 **특정 rollout GPU 1개를 강하게 바쁘게 만들 가능성**이 큽니다.
- 반대로 `repeated no-op action`, `invalid progress`, `짧은 generate 뒤 tool/action phase`는 **all-GPU 0% window를 만드는 쪽**에 더 가깝습니다.

즉 “bad trajectory behavior”는 한 종류가 아니라:

```text
1. one-GPU busy를 만드는 bad behavior
2. all-GPU idle을 만드는 bad behavior
```

가 섞여 있습니다.

이런 trajectory가 많으면, active slot 수와 무관하게 **실제 SGLang generate RPC 공급이 성기고 bursty**해집니다.

### 8.5 `timing_s/agent_loop/tool_calls/*`는 parser 시간이 아니다

이 점도 util 해석에서 중요합니다.

`tool_calls` 타이머는 parser micro-cost가 아니라:

- WebOSGym action HTTP round-trip
- screenshot 포함 응답 수신
- 이미지 decode

까지 포함합니다.

즉 이 값은 “외부 action/screenshot 왕복 전체 비용”입니다.

current run log 기준 예시:

- `timing_s/agent_loop/tool_calls/mean`
  - 약 `2.17s`
  - `5.36s`
  - `7.45s`
  - `11.94s`
  - `14.33s`
  - `15.54s`

또한 Surfgym runtime에는 screenshot 전 hard-coded `await asyncio.sleep(1)`이 있습니다.

따라서 action/screenshot은 분명 **무시할 수 없는 비용**입니다. 다만 이것도 util 붕괴의 단독 root cause는 아닙니다.

### 8.6 Rejected. “abort가 긴 GPU 0% 구간의 직접 원인이다”

이것도 현재는 과장입니다.

abort의 직접 효과는 더 정확히:

```text
abort
-> infra_abort marker
-> prompt group drop
-> usable completed sample 감소
-> learner queue starvation 악화
```

입니다.

즉 abort는 **sample loss / starvation의 직접 원인**이지,

```text
all rollout GPUs 0%가 오래 지속되는 현상
```

자체의 가장 직접적인 원인이라고 쓰면 틀립니다.

현재 코드에서 abort 뒤에는 바로 다음 prompt generate로 재진입하지 않고:

```text
abort_all_requests
-> sleep_replicas
-> weight update
-> finalize
-> wake_up_replicas
-> resume_generation
```

을 거칩니다. 따라서 abort는 sync non-generation window의 일부이긴 하지만, **긴 idle 자체를 설명하는 단일 원인**은 아닙니다.

### 8.7 Revised explanation for the current low-util windows

2026-06-20 기준으로, 현재 관측된 낮은 util은 아래처럼 정리하는 것이 가장 정확합니다.

```text
1. active_tasks는 nominal trajectory/task 수이지, live generate request 수가 아니다
2. sync가 들어간 window에서는 rollout non-generation 구간이 실제로 수십~수백 초 지속될 수 있다
3. sync 밖에서도 trajectory들은 짧은 generate 뒤 tool/action/screenshot phase에 자주 몰린다
4. bad trajectory behavior는 next-generate 공급을 sparse / bursty 하게 만든다
5. sparse burst가 들어갈 때는 특정 rollout GPU 1개만 강하게 바쁠 수 있다
6. burst 사이의 non-generate 구간에서는 4개 rollout GPU 전체가 동시에 0%에 가까울 수 있다
7. screenshot 1초 floor와 prompt-group coupling은 이 현상을 더 악화시키는 amplifier다
```

핵심은:

**지금 util 문제는 단일 원인이 아니라, `긴 sync window`와 `sparse next-generate supply`가 겹쳐서 만들어진다고 보는 것이 현재 가장 정확합니다.**

### 8.8 What remains true from the earlier analysis

아래는 여전히 유효합니다.

- screenshot 1초 floor는 확정 손실이다
- prompt-group barrier는 공급 희소성을 증폭한다
- long response / long-lived trajectory는 drain 시간을 늘린다
- sync/pause_generation(reader-lock drain) 경로는 특정 stall episode에서 매우 강한 원인이다
- 현재 run에서 sync non-generation wall time은 실제로 작지 않다

다만 아래처럼 쓰면 틀립니다.

```text
"util이 낮은 이유는 전부 sync stall 때문이다"
"util이 낮은 이유는 전부 prompt-group barrier 때문이다"
"util이 낮은 이유는 전부 screenshot 1초 sleep 때문이다"
"util이 낮은 이유는 전부 abort 때문이다"
"장문 generation이 많으니 all-GPU util도 항상 높아야 한다"
```

더 정확히는:

- sync window는 **all-GPU 0%**의 직접 원인 중 하나
- sparse supply는 **1-GPU busy / all-GPU idle alternating pattern**의 직접 원인
- abort는 **sample loss / starvation**의 직접 원인

입니다.

### 8.9 현재 시점에서 도움이 되는 체크포인트

이번 분석에서는 아래 구분이 특히 도움이 됐습니다.

1. 지금 보는 window가 `sync형`인가 `non-sync형`인가
   - sync형: `timing_s/param_sync` long window
   - non-sync형: sync 없이 all-GPU 0% 또는 1-GPU busy
2. sync형이면
   - pause_generation / update / wake_up / resume 쪽을 먼저 보는 것이 설명력이 컸다
3. non-sync형이면
   - trajectory가 실제로 다음 generate를 잘 공급하고 있는가
   - repeated same action
   - no-op click loop
   - invalid-action loop
   - 짧은 generate 뒤 tool/action phase 몰림
   - tool-call 없는 장문 generation이 one-GPU busy를 만들고 있지는 않은가
4. 그 다음에 screenshot floor / barrier / image span 같은 amplifier를 보면 해석이 덜 엉켰다

즉 현재 문맥에서는 “active slot 수”나 “group barrier 존재”만으로 GPU util을 바로 설명하지 않는 편이 더 잘 맞았습니다.

### 8.10 이번까지 약해졌거나 과도했던 설명들

아래 설명들은 이번 시점 기준으로는 반박되었거나, 적어도 그대로 쓰면 과도합니다.

1. `active_tasks_size가 크니 GPU generation도 많을 것이다`
2. `FullyAsyncAgentLoopWorker actor가 사실상 직렬 처리일 것이다`
3. `prompt-group barrier 하나만으로 긴 GPU 0%가 설명된다`
4. `screenshot 1초 sleep 하나가 전부다`
5. `sticky session이 특정 GPU 하나에 영구적으로 박아 넣었다`
6. `abort 그 자체가 긴 0%의 직접 원인이다`
7. `장문 generation이 많으니 4개 rollout GPU가 항상 계속 바빠야 한다`

이 목록은 앞으로의 행동을 제한하려는 규칙이라기보다, **현재까지의 관측으로는 그대로 다시 쓰기 어려워진 설명들**을 모아 둔 것입니다.
