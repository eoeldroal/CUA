# Async HPT GPU Util Root Cause Notes

이 문서는 `tau_star_457` 기반 fully async HPT run의 낮은 GPU util 원인 분석 전용 메모리입니다.

목적은 두 가지입니다.

1. 이미 반박된 가설을 다시 반복하지 않기
2. `관측 사실`, `해석`, `미확정`, `다음 측정`을 분리해서 엉킨 분석을 막기

## 0. 2026-06-26 addendum: trajectory scheduler + partial rollout 이후의 현재 결론

이 섹션은 `hpt_pr451_resume_gs25_partial_20260626_033453` run을 기준으로
작성합니다. 이 run은 사용자 요청으로 종료됐고, 최신 저장 checkpoint는 아래입니다.

```text
/NHNHOME/OSWorld/checkpoints/HPT_main/qwen35_9b_hpt_pr451_457_rows_444_tau_v1/global_step_35
```

현재 실행 설정은 아래와 같습니다.

```text
rollout.n = 6
trainer.n_gpus_per_node = 4
rollout.n_gpus_per_node = 4
async_hpt.trajectory_scheduler.enabled = True
async_training.partial_rollout = True
async_training.max_inflight_prompt_groups = 12
async_training.max_completed_prompt_groups = 24
actor_rollout_ref.rollout.agent.num_workers = 4
actor_rollout_ref.rollout.multi_turn.max_assistant_response_tokens = 4096
data.max_response_length = 51200
```

따라서 nominal active attempt cap은 여전히 아래입니다.

```text
max active trajectory attempts = 12 * 6 = 72
```

### 0.0 제일 중요한 관측

`partial_rollout=True`는 sync-induced abort/drop 문제를 실제로 크게 줄였습니다.

```text
previous scheduler run:
  log: hpt_pr451_resume_gs11_scheduler_20260625_032003.log
  partial_rollout = False
  Dropped HPT trajectory-scheduler group = 194
  GenerationAbort = 116
  failure_reason='infra_abort' = 193

latest partial run:
  log: hpt_pr451_resume_gs25_partial_20260626_033453.log
  partial_rollout = True
  Dropped HPT trajectory-scheduler group = 0
  GenerationAbort = 0
  failure_reason='infra_abort' = 0
```

즉 `partial_rollout=True` 자체를 "drop을 줄이지 못한 조치"로 해석하면 안 됩니다.
이 조치는 적어도 이번 run에서는 abort/drop 손실을 제거했습니다.

하지만 rollout GPU util은 여전히 낮았습니다.

```text
monitor source:
  logs/nohup/hpt_pr451_resume_gs25_partial_gpu1s_20260626_042216.log

rollout GPUs 4-7:
  mean util ~= 13.4%
  median util ~= 1.2%
  all four rollout GPUs zero ~= 44.9% of samples
  any rollout GPU active ~= 45.9% of samples
  two or more rollout GPUs active ~= 12.3% of samples

all-zero contiguous windows before SIGTERM:
  >= 20s windows = 53
  p50 duration ~= 24.7s
  p90 duration ~= 42.5s
  max duration ~= 77.2s
```

이 수치는 SGLang capacity가 부족한 것이 아니라, SGLang에 generation request가
지속적으로 공급되지 않는다는 기존 결론을 강화합니다.

다만 이 run은 `VERL_ROLLOUT_TRACE=1`이 꺼져 있었기 때문에, all-zero window를
`tool/action/observe`, `prompt_build`, `remote_generate 내부 대기`, `SGLang admission`
중 하나로 완전히 분리할 수는 없습니다. 같은 window 안에서 `ServerPayload`와
`UnitTrace`가 일부 보이기는 하지만, 로그는 `[repeated ... across cluster]`로 압축되고
phase trace가 없어서 결정적 증거로 쓰기에는 부족합니다.

이 판단은 아래 보조 분석기로 재확인했습니다.

```bash
python -m WebOSWorld.diagnostics.analyze_hpt_idle_windows \
  --log logs/nohup/hpt_pr451_resume_gs25_partial_20260626_033453.log \
  --gpu-log logs/nohup/hpt_pr451_resume_gs25_partial_gpu1s_20260626_042216.log \
  --gpus 4,5,6,7 \
  --min-idle-seconds 20
```

결과:

```text
gpu_samples in HPT log time range = 31674
rollout_trace_events = 0
>=20s all-zero windows = 53
duration p50 ~= 24.7s
duration p90 ~= 42.6s
duration max ~= 77.2s

legacy events inside long all-zero windows:
  server_payload = 64
  unit_trace = 8
  windows_with_no_legacy_events = 24
```

따라서 기존 로그만으로는 phase를 확정할 수 없지만, 긴 all-zero window의 상당수는
`ServerPayload`/`UnitTrace` 같은 WebOSGym-side legacy event도 동반하지 않았습니다.
이 점은 `tool/action/observe` 단독 병목 가설을 약하게 만듭니다.

#### 0.0.1 2026-06-26 live 분리 실험: action/observe와 prompt_build 후보 축소

`hpt_pr451_resume_gs25_partial_20260626_033453` run에는 phase trace가 없으므로,
같은 SurfGym gateway/protocol을 직접 호출하는 작은 실험으로 WebOSGym 계층을 먼저
분리했습니다. 이 실험은 모델 generation을 제외하고, HPT tool path가 실제로 쓰는
`start -> action -> reward` HTTP payload를 그대로 사용했습니다.

단일 trajectory 실험:

```text
task = spreadsheet_table_create_3_6
start: 1.7s ~ 1.8s
action: mean ~= 1.25s, max ~= 1.39s
reward: 19ms ~ 62ms
```

32-way 동시 action stress:

```text
actual object = verl.tools.web_osgym_tool.WebOsGymTool
path = create -> execute_action_bundle(MOVE_TO) -> calc_reward
start p50 ~= 2.54s
start p90 ~= 2.87s
start max ~= 3.01s
action p50 ~= 1.96s
action p90 ~= 2.09s
action max ~= 2.45s
reward p50 ~= 0.37s
reward p90 ~= 0.61s
reward max ~= 0.65s
errors = 0
```

72-way 동시 stress 재측정:

```text
actual object = verl.tools.web_osgym_tool.WebOsGymTool
task source = current HPT train.parquet extra_info.task_id
path = create -> execute_action_bundle(MOVE_TO) -> calc_reward
wall ~= 15.42s
success = 72 / 72

start:
  p50 ~= 3.19s
  p90 ~= 7.86s
  p99 ~= 12.97s
  max ~= 13.95s

action:
  p50 ~= 1.51s
  p90 ~= 2.44s
  p99 ~= 2.70s
  max ~= 2.88s

reward:
  p50 ~= 0.18s
  p90 ~= 0.84s
  p99 ~= 0.91s
  max ~= 0.94s

total:
  p50 ~= 5.85s
  p90 ~= 9.20s
  p99 ~= 14.46s
  max ~= 15.28s
```

해석:

```text
반복 action/observe 자체:
  20s~77s all-zero window를 설명하기에는 너무 짧고 안정적입니다.
  따라서 현재는 주원인 후보에서 낮춥니다.

start/allocate:
  72-way 재측정에서는 timeout 없이 모두 성공했습니다.
  start는 p90 7.86s, max 13.95s까지 늘지만, 여전히 20s~77s
  all-zero window를 단독으로 설명하기에는 부족합니다.
  다만 start는 action보다 훨씬 무거우므로 max_inflight를 더 올릴 때는
  별도 리스크로 유지합니다.

prompt text/tokenization/materialization:
  latest partial run dump 837 rows 기준 JSON parse p50 ~= 0.49ms, p90 ~= 0.67ms,
  max ~= 9.3ms입니다.
  dump 내부 문자열 scan도 p50 ~= 0.004ms, p90 ~= 0.005ms입니다.
  따라서 순수 Python text/materialization scan은 20s~77s all-zero window의
  주원인으로 보기 어렵습니다.

agent-side prompt_build:
  실제 global_step_35 actor_merged_hf AutoProcessor와 같은 message shape로
  apply_chat_template를 재측정했습니다.
  image placeholders 24장 기준 p50 < 1ms, 40장 기준 p50 < 1ms였습니다.
  따라서 여기서 말하는 prompt_build가 agent process의 chat-template/token-id
  구성이라면 주원인 후보에서 낮춥니다.
```

#### 0.0.2 현재 HPT dump의 계측 한계

최신 partial run의 rollout dump도 확인했습니다.

```text
source:
  logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260626_033453

assistant_turns = 19546
generation.remote_generate_ms:
  null = 19546
  non-null = 0

generation.server_id:
  null = 19546

image_count:
  p50 = 8
  p90 = 18
  p99 = 21
  max = 23

response_token_count:
  p50 = 461
  p90 = 1125
  p99 = 2836
  max = 8192

stop_reason:
  stop = 19364
  length = 182
```

재현 명령:

```bash
python -m WebOSWorld.diagnostics.summarize_rollout_dump \
  logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260626_033453
```

즉 현재 dump는 "몇 장의 이미지와 몇 개의 response token을 생성했는지"는
보여주지만, 실제 HPT run에서 `remote_generate`가 몇 초 걸렸는지는 보여주지
못합니다.

코드상 원인도 확인됐습니다. 기본 `FullyAsyncLLMServerManager.generate()`는
`rollout_remote_generate_ms`, `rollout_server_id`, `rollout_request_instance_id`를
`TokenOutput.extra_fields`에 넣습니다. 하지만 fully-async partial rollout wrapper는
여러 generate 결과를 이어붙인 뒤 최종 `TokenOutput.extra_fields`에 아래 값만 다시
넣습니다.

```text
global_steps
min_global_steps
max_global_steps
partial_rollout_resume_count
```

따라서 이 run의 partial rollout path에서는 generation timing 진단 필드가 최종
dump까지 전달되지 않았습니다. 이 상태에서는 기존 dump만으로 all-zero window를
`remote_generate`와 직접 join할 수 없습니다.

2026-06-26 보강:

```text
FullyAsyncLLMServerManager partial rollout wrapper:
  rollout_remote_generate_ms를 chunk별 합산값으로 보존
  rollout_remote_generate_chunk_count 추가
  rollout_server_id / request_id / request_instance_id 등 마지막 chunk 진단값 보존

WebOsGymToolAgentLoop generation dump:
  remote_generate_chunk_count 노출
```

검증:

```text
tests/experimental/fully_async_policy/test_partial_rollout_resume.py
  test_partial_rollout_resume_preserves_rollout_diagnostics

tests/experimental/agent_loop/test_web_tool_agent_loop_on_cpu.py
  test_generation_preserves_recovered_partial_rollout_without_infra_abort
```

따라서 기존 run은 소급해서 복구할 수 없지만, 다음 diagnostic run부터는 dump의
`generation.remote_generate_ms`와 `generation.remote_generate_chunk_count`를 함께
볼 수 있습니다. 그래도 all-zero window와 phase를 정확히 join하려면
`VERL_ROLLOUT_TRACE=1`을 함께 켜는 것이 가장 좋습니다.

#### 0.0.3 SGLang 보조 로그

SGLang 보조 로그도 확인했습니다. 이 로그는 HPT run 자체가 아니라
`global_step_35/actor_merged_hf`를 띄운 standalone VLMEval SGLang 로그라서
직접 증거는 아닙니다. 다만 같은 모델/서버 계열에서 아래 현상이 보입니다.

재현 명령:

```bash
python -m WebOSWorld.diagnostics.summarize_sglang_log \
  /NHNHOME/OSWorld/VLMEvalKit/logs/qwen35_hpt_pr451_457_rows_444_tau_step35_sglang.nohup.out
```

```text
source:
  /NHNHOME/OSWorld/VLMEvalKit/logs/qwen35_hpt_pr451_457_rows_444_tau_step35_sglang.nohup.out

Prefill batch lines:
  count = 6335
  #queue-req nonzero = 0 / 6335
  #pending-token p90 ~= 54878
  #pending-token p99 ~= 64949
  estimated prefill duration p50 ~= 1.91s
  estimated prefill duration p90 ~= 13.22s
  estimated prefill duration p99 ~= 19.15s
  estimated prefill duration max ~= 360.74s

Decode batch lines:
  count = 24419
  #queue-req nonzero = 0 / 24419
  #full-token p90 ~= 79422
  #full-token p99 ~= 151787
  decode throughput p50 ~= 86.94 tok/s
  decode throughput p90 ~= 185.54 tok/s

QwenVLProcessor perf lines:
  count = 2439
  total_ms p50 ~= 837.8
  total_ms p90 ~= 1262.5
  total_ms p99 ~= 1313.8
  total_ms max ~= 1718.6
```

같은 요약기를 step11/step25/no-tau step36 로그에 적용해도 `queue_req_nonzero=0`은
같았습니다. 반면 prefill 추정 시간은 p90이 대략 13~22초였고, p99/max는 훨씬 더
길었습니다. 따라서 SGLang admission queue가 명시적으로 꽉 차서 밀린다는 가설은
약하고, 들어온 요청의 long-context prefill/decode 실행 시간이 길어지는 가설이 더
강합니다.

추가로 같은 standalone SGLang 서버에 OpenAI-compatible multimodal request를 직접
보냈습니다. 입력 이미지는 최신 HPT rollout dump의 실제 WebOSGym screenshot을
사용했고, 출력은 `max_tokens=16`으로 제한했습니다. 이 실험은 이미 VLMEval이
같은 서버를 사용 중인 상태에서 수행됐으므로 isolated benchmark가 아닙니다. 하지만
`remote_generate` 계층 자체가 20초급 지연을 만들 수 있는지 보는 smoke로는 유효합니다.

```text
server:
  http://127.0.0.1:30000/v1
model:
  /NHNHOME/OSWorld/checkpoints/HPT_main/qwen35_9b_hpt_pr451_457_rows_444_tau_v1/global_step_35/actor_merged_hf
image source:
  logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260626_033453/step_478/.../images

image_count=1:
  prompt_tokens = 2076
  latency_s = 26.375, 0.405

image_count=6:
  prompt_tokens = 12286
  latency_s = 2.227, 22.979

image_count=12:
  prompt_tokens = 24539
  latency_s = 24.295, 26.738

image_count=24:
  interrupted before completion to avoid disturbing the external eval run
```

동시에 SGLang debug log에는 아래 형태가 반복됐습니다.

```text
#queue-req: 0
#pending-token: tens of thousands
#full token: 70k ~ 230k
running-req: 1 ~ 3
```

따라서 이 probe는 `remote_generate` 지연을 직접 재현합니다. 다만 서버가 이미 외부
VLMEval 요청을 처리 중이었으므로, 이 숫자를 HPT의 절대 latency로 사용하면 안 됩니다.
정확한 HPT 원인 분리는 dedicated short diagnostic run에서만 가능합니다.

따라서 현재 후보는 더 좁혀서 아래처럼 봅니다.

```text
낮아진 후보:
  tool/action/observe 반복 처리
  agent-side prompt_build/chat-template/tokenization
  SGLang admission queue 자체

강하게 남은 후보:
  remote_generate 내부의 multimodal prefill / vision 처리 / scheduler 실행 long-tail
  trainer weight sync와 rollout generation 공급의 시간적 간섭
  긴 trajectory tail 때문에 active attempt slot은 꽉 차지만 실제 generation request는 sparse해지는 구조
```

다만 HPT main run은 `VERL_ROLLOUT_TRACE=1` 없이 실행됐으므로, all-zero window와
`remote_generate_begin/done`, `web_tool.action_http_begin/done`, `prompt_build`를
직접 join한 증거는 아직 없습니다. 다음 short diagnostic run에서는 반드시 phase
trace를 켜야 합니다.

#### 0.0.4 현실 분리 실험

2026-06-26에는 네 후보를 실제 경로에 가깝게 다시 분리했습니다.

첫째, WebOSGym gateway/client 경로를 72-way로 직접 실행했습니다. 각 episode는
실제 `WebOsGymClient`를 사용해 아래 순서를 수행했습니다.

```text
start
  -> screenshot base64 decode
  -> action(MOVE_TO)
  -> screenshot base64 decode
  -> reward close
```

결과:

```text
wall_ms = 8661.5
success = 72 / 72

start_ms:
  p50 = 3055.8
  p90 = 7789.7
  p99 = 8271.3
  max = 8320.5

action_ms:
  p50 = 191.2
  p90 = 743.4
  p99 = 857.6
  max = 875.0

reward_close_ms:
  p50 = 184.9
  p90 = 410.5
  p99 = 813.1
  max = 912.5

total_ms:
  p50 = 3543.1
  p90 = 7878.9
  p99 = 8472.4
  max = 8509.9
```

따라서 WebOSGym action/observe 반복은 현재 관측된 20~77초 all-zero window의
직접 원인으로 보기 어렵습니다. `start`/allocation은 수 초 단위로 커질 수 있으나,
rollout 중 반복되는 action/observe는 p99도 1초 미만입니다.

둘째, 실제 `Qwen/Qwen3.5-9B` processor와 WebOSGym tool schema를 사용해
agent-side prompt build 비용을 측정했습니다. 메시지는 HPT dataset row의 `prompt`
형태를 기준으로 만들고, screenshot 수만 늘렸습니다.

```text
image_count=1:
  p50 = 90.0 ms
  p90 = 123.0 ms
  max = 140.2 ms
  prompt_ids = 1383

image_count=4:
  p50 = 211.6 ms
  p90 = 218.4 ms
  max = 218.6 ms
  prompt_ids = 4206

image_count=8:
  p50 = 369.9 ms
  p90 = 375.4 ms
  max = 376.7 ms
  prompt_ids = 7970

image_count=16:
  p50 = 696.6 ms
  p90 = 709.8 ms
  max = 713.9 ms
  prompt_ids = 15498

image_count=22:
  p50 = 937.1 ms
  p90 = 957.3 ms
  max = 970.3 ms
  prompt_ids = 21144
```

따라서 prompt build/chat-template/processor input construction도 단독으로
20~77초 all-zero window를 설명하기 어렵습니다. 다만 이미지 수 증가는 downstream
SGLang prefill/decode의 effective context를 크게 만들기 때문에 generation long-tail의
원인으로는 여전히 중요합니다.

셋째, 기존 HPT partial run의 1초 GPU log와 nohup log를 다시 join했습니다.

```bash
python -m WebOSWorld.diagnostics.analyze_hpt_idle_windows \
  --log logs/nohup/hpt_pr451_resume_gs25_partial_20260626_033453.log \
  --gpu-log logs/nohup/hpt_pr451_resume_gs25_partial_gpu1s_20260626_042216.log \
  --gpus 4,5,6,7 \
  --min-idle-seconds 20
```

```text
rollout_trace_events = 0
all-zero windows >= 20s = 53
duration:
  p50 = 24.719s
  p90 = 42.552s
  max = 77.156s

legacy events inside long all-zero windows:
  server_payload = 64
  unit_trace = 8
  windows_with_no_legacy_events = 24
```

이 run에는 `VERL_ROLLOUT_TRACE=1`이 없었으므로 phase-level 확정은 불가능합니다.
그러나 긴 idle window 상당수가 WebOSGym payload 로그 없이 지나갑니다. 이 역시
환경 action 자체가 주원인이라는 가설을 약화시킵니다.

넷째, standalone SGLang 로그를 다시 요약했습니다.

```text
Prefill:
  count = 6482
  queue_req_nonzero = 0
  pending_tokens p90 ~= 55373.8
  estimated_ms p90 ~= 13276.6
  estimated_ms p99 ~= 20432.6
  estimated_ms max ~= 360736.2

Decode:
  count = 24772
  queue_req_nonzero = 0
  full_tokens p90 ~= 79862.9
  full_tokens p99 ~= 151623.1

QwenVLProcessor:
  count = 2467
  total_ms p50 ~= 848.6
  total_ms p90 ~= 1263.5
  total_ms p99 ~= 1313.7
  total_ms max ~= 1718.6
```

따라서 SGLang admission/routing queue가 꽉 차서 기다리는 증거도 약합니다.
반대로 long-context prefill/decode가 길어지는 증거가 더 강합니다.

현재의 현실적 판정:

```text
거의 배제:
  WebOSGym action/observe 자체
  agent-side prompt build 자체

약화:
  SGLang admission queue / routing queue 포화

남은 핵심:
  remote_generate 내부 long-context prefill/decode long-tail
  partial rollout으로 살아난 긴 trajectory가 active slot을 오래 점유하는 현상
  group 완성까지 trainer queue가 비는 구조
```

### 0.1 왜 "drop은 줄었는데 util은 낮은가"

현재 가장 그럴듯한 원인 체인은 아래입니다.

```text
partial_rollout=True
  -> sync abort로 버려지던 trajectory를 이어서 살림
  -> infra_abort/drop은 사라짐
  -> 하지만 이전에는 drop됐을 긴 trajectory가 끝까지 실행됨
  -> 평균 turn / response length / processing time 증가
  -> active attempt slot 72개가 더 오래 점유됨
  -> 긴 action/observe/prompt rebuild/generate loop가 더 오래 유지됨
  -> SGLang request supply는 여전히 sparse/bursty
  -> GPU util은 낮게 유지됨
```

실제 metric도 이 방향을 지지합니다.

재현 명령:

```bash
python -m WebOSWorld.diagnostics.summarize_hpt_trainer_metrics \
  logs/nohup/hpt_pr451_resume_gs11_scheduler_20260625_032003.log

python -m WebOSWorld.diagnostics.summarize_hpt_trainer_metrics \
  logs/nohup/hpt_pr451_resume_gs25_partial_20260626_033453.log

python -m WebOSWorld.diagnostics.summarize_hpt_trajectory_groups \
  logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260625_032003

python -m WebOSWorld.diagnostics.summarize_hpt_trajectory_groups \
  logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260626_033453
```

```text
previous scheduler run:
  metric_lines = 13
  timing_s/step:
    p50 = 3330.6
    p90 = 4885.4
    max = 5328.6
  timing_s/gen:
    p50 = 2965.4
    p90 = 4473.7
    max = 4968.3
  trainer idle ratio:
    p50 = 0.909
    p90 = 0.932
    max = 0.934
  active_tasks_size:
    p50 = 72
    max = 72
  pending_queue_size:
    p50 = 128
    max = 128
  mq_queue_size:
    p50 = 0
    max = 0
  stranded_completed_attempts:
    p50 = 20.0
    p90 = 26.9
    max = 29.25

latest partial run:
  metric_lines = 8
  timing_s/step:
    p50 = 2817.4
    p90 = 3557.5
    max = 3795.7
  timing_s/gen:
    p50 = 2497.6
    p90 = 3148.2
    max = 3387.2
  trainer idle ratio:
    p50 = 0.868
    p90 = 0.907
    max = 0.941
  active_tasks_size:
    p50 = 72
    max = 72
  pending_queue_size:
    p50 = 128
    max = 128
  mq_queue_size:
    p50 = 0
    max = 0
  stranded_completed_attempts:
    p50 = 20.25
    p90 = 33.23
    max = 34.33
  partial_ratio:
    p50 = 0.415
    p90 = 0.497
    max = 0.525
```

Trainer metric line 상관도도 확인했습니다. 표본 수가 작기 때문에 절대적인 통계로
해석하면 안 되지만, 어느 계층이 step time을 지배하는지 보는 데는 유효합니다.

```text
previous scheduler run:
  corr(timing_s/step, timing_s/gen) = 0.998
  corr(timing_s/gen, processing_time/max) = 0.810
  corr(timing_s/gen, trainer_idle_ratio) = 0.290

latest partial run:
  corr(timing_s/step, timing_s/gen) = 0.989
  corr(timing_s/gen, trainer_idle_ratio) = 0.762
  corr(timing_s/gen, processing_time/max) = 0.390
  corr(timing_s/gen, num_turns/mean) = 0.366
```

그리고 partial run의 각 trainer metric line에서 아래 값은 변하지 않았습니다.

```text
active_tasks_size = 72
pending_queue_size = 128
mq_queue_size = 0
```

이 조합이 의미하는 바는 중요합니다.

```text
pending_queue_size = 128:
  rollouter가 새 dataset row를 못 받아서 쉬는 상태가 아님

active_tasks_size = 72:
  trajectory attempt slot은 꽉 차 있음

mq_queue_size = 0:
  trainer가 소비할 완성 RolloutSample group은 거의 없음
```

따라서 현재 병목은 “일감 부족”이 아니라 아래에 가깝습니다.

```text
많은 trajectory attempt가 active slot을 잡고 오래 실행 중
  -> 일부 attempt는 길게 survive
  -> prompt group 완성이 늦어짐
  -> trainer queue는 비어 있음
  -> trainer step 대부분이 generation/collection wait
```

즉 partial rollout은 sync abort/drop으로 사라지던 샘플을 살렸지만, 그 결과 더 긴
trajectory가 끝까지 살아남아 active slot과 group completion을 오래 붙잡았습니다.
이것이 drop 감소와 util 개선이 동시에 나타나지 않은 가장 강한 설명입니다.

Trainer collection wait line도 별도로 요약했습니다.

재현 명령:

```bash
python -m WebOSWorld.diagnostics.summarize_hpt_collection_waits \
  logs/nohup/hpt_pr451_resume_gs11_scheduler_20260625_032003.log

python -m WebOSWorld.diagnostics.summarize_hpt_collection_waits \
  logs/nohup/hpt_pr451_resume_gs25_partial_20260626_033453.log
```

```text
previous scheduler run:
  collection_lines = 52
  completed_samples = 4 / 4 for every collection
  wait_seconds:
    p50 = 673.875
    p90 = 1749.327
    p99 = 2368.835
    max = 2436.900
  mq_len:
    p50 = 0
    max = 0

latest partial run:
  collection_lines = 33
  completed_samples = 4 / 4 for every collection
  wait_seconds:
    p50 = 638.590
    p90 = 1005.792
    p99 = 1767.114
    max = 2003.860
  mq_len:
    p50 = 0
    max = 0
```

이 수치는 partial rollout이 collection wait tail을 줄인 면은 있음을 보여줍니다.
하지만 여전히 trainer가 RolloutSample 4개를 모으는 데 median 10분 이상을 기다립니다.
따라서 “조치가 완전히 역효과였다”기보다는 아래처럼 보는 것이 더 정확합니다.

```text
좋아진 점:
  abort/drop 감소
  collection wait p90 감소

여전히 나쁜 점:
  trainer queue는 계속 비어 있음
  active trajectory는 계속 꽉 차 있음
  살아남은 trajectory가 길어져 trainable group 완성까지 오래 걸림
```

따라서 다음 최적화는 partial rollout을 끄는 방향이 아니라, 살아남은 긴 trajectory가
group completion과 GPU request supply를 오래 막지 않도록 제한하거나 분리하는 방향이어야
합니다. 단, 기존 WebOSGym windowing path는 correctness issue 때문에 사용하지 않습니다.

Dump-level trajectory group comparison:

```text
previous scheduler run:
  summary_files = 2830
  prompt groups = 476
  termination:
    system_stop = 1197
    model_done = 1067
    tool_response_budget_exhausted = 565
  num_turns:
    p50 = 22
    p90 = 42
    p99 = 46
  group_max_turns:
    p50 = 36
    p90 = 44
    p99 = 46
  group_turn_gap:
    p50 = 17
    p90 = 34
    max = 42
  tool_budget_exhausted_groups = 234 / 476

latest partial run:
  summary_files = 1303
  prompt groups = 220
  termination:
    tool_response_budget_exhausted = 574
    model_done = 554
    system_stop = 175
  num_turns:
    p50 = 34
    p90 = 42
    p99 = 46
  group_max_turns:
    p50 = 40
    p90 = 44
    p99 = 46
  group_turn_gap:
    p50 = 12
    p90 = 34
    max = 40
  tool_budget_exhausted_groups = 163 / 220
```

이 비교는 중요합니다. partial rollout은 abort/drop을 줄였지만, 그 결과 trainer까지
도달하는 trajectory attempt의 median turn이 `22 -> 34`로 커졌습니다. 또한 최신
partial run에서는 `tool_response_budget_exhausted`가 summary file 기준 최대 termination
reason이 됐습니다. 따라서 scheduler가 slot을 더 빨리 회수하더라도, 실제로 살아남아
실행되는 attempt 하나하나가 훨씬 오래 active slot을 붙잡습니다.

따라서 현재 결론은 미묘합니다.

```text
partial rollout improves:
  abort/drop loss
  average trainer step time in this sample
  average trainer idle ratio

partial rollout worsens or exposes:
  per-trajectory lifetime
  long-tail processing time
  mean turn count
  mean response length
  stranded completed attempts
```

즉 "오히려 효율성을 저해했다"는 관측은 완전히 틀렸다고 보기 어렵지만, 정확한
표현은 아래가 맞습니다.

```text
partial rollout은 drop 손실을 줄이는 데는 성공했다.
하지만 남은 bottleneck인 request supply density를 해결하지 못했고,
drop되던 긴 trajectory를 살리면서 long-tail 비용을 더 보이게 만들었다.
```

2026-06-26 mitigation decision:

```text
Change only:
  max_assistant_response_tokens: 8192 -> 4096

Keep unchanged:
  max_user_turns = 36
  max_assistant_turns = 36
  data.max_response_length = 51200
  partial_rollout = True
  max_inflight_prompt_groups / max_completed_prompt_groups = 12 / 24
```

이 결정은 모델의 전체 탐색 horizon을 줄이려는 것이 아닙니다. 최신 partial run에서
단일 assistant turn의 `response_token_count`는 p99가 약 `2836`, max가 `8192`였고,
`4096` 이상 turn은 전체 turn의 약 `0.3%` 수준이었습니다. 따라서 `4096` cap은
일반적인 reasoning budget을 건드리기보다 one-turn runaway tail만 자르는 완화책입니다.

반대로 `data.max_response_length`만 크게 낮추는 방식은 현재 분포상 정밀하지 않습니다.
최신 partial run의 누적 `response_end_total`은 p50부터 이미 약 `49337`이라,
`32768` 같은 total cap은 straggler만 자르는 것이 아니라 trajectory의 절반 이상을
조기 종료합니다. 그래서 total cap은 이번 완화에서 유지합니다.

### 0.2 현재 남은 병목의 좁힌 표현

현재 가장 좁힌 병목은 아래입니다.

```text
active attempt cap = 72
AgentLoopWorker actor count = 4
rollout GPU = 4
prompt group은 rollout.n=6 완성 후에만 trainer로 이동
completed attempt는 accumulator에 stranded될 수 있음
```

실제 로그에서도 AgentLoopWorker actor는 4개만 확인됐습니다.

```text
previous scheduler run:
  FullyAsyncAgentLoopWorker pids = 4

latest partial run:
  FullyAsyncAgentLoopWorker pids = 4
```

코드상으로도 `FullyAsyncAgentLoopManager.generate_sequences_single()`은 one-row
attempt를 `_select_best_worker()` round-robin으로 worker 하나에 보냅니다. HPT
trajectory scheduler는 attempt별로 `generate_sequences_single(attempt_batch)`를
호출합니다.

단, 여기서 중요한 정정이 있습니다.

```text
Ray version:
  2.55.1

Ray async actor default max_concurrency:
  1000
```

`FullyAsyncAgentLoopWorker`는 async method를 가진 Ray actor입니다. 따라서
`agent.num_workers=4`를 "동시에 trajectory 4개만 실행 가능"한 하드캡으로 해석하면
틀립니다. 한 actor 안에서도 여러 async `generate_sequences_for_queue()` 호출이
interleave될 수 있습니다.

따라서 현재 좁힌 표현은 아래가 더 정확합니다.

```text
agent.num_workers=4
  = Ray actor / event-loop shard 수가 4개
  != 동시 trajectory 실행 하드캡 4개

worker 수 증가는
  event-loop/CPU-side fanout,
  per-actor shared state contention,
  round-robin 분산
을 개선할 수 있는 후보일 뿐,
현재 evidence만으로 주원인이라고 단정하면 안 됨
```

즉 scheduler는 slot release boundary를 trajectory attempt로 내렸지만,
trainer-facing contract는 여전히 prompt group입니다. 그래서 아래 현상이 남습니다.

```text
attempt 일부 완료
  -> active task slot은 회수 가능
  -> 새 attempt는 시작 가능

하지만 같은 prompt group의 나머지 attempt가 늦음
  -> HptRolloutGate / MessageQueue / Trainer로는 아직 못 감
  -> completed attempt가 accumulator에 stranded
  -> trainer idle이 높음
```

최신 run의 `stranded_completed_attempts` 평균은 약 23개입니다. 이는 완성된 attempt가
적지 않게 존재하지만, prompt group 완성 조건 때문에 trainer로 바로 흐르지 못한다는
뜻입니다.

### 0.3 이번 run만으로 확정하면 안 되는 것

아래는 아직 확정하지 않습니다.

```text
"partial_rollout=True가 전체 throughput을 악화시켰다"
```

이 주장은 현재 evidence만으로는 너무 강합니다. 같은 로그 기준 평균 step time은
이전 scheduler run보다 낮아졌기 때문입니다.

```text
previous mean timing_s/step ~= 3529.6s
latest mean timing_s/step   ~= 2799.4s
```

다만 최신 run의 마지막 logged step은 느렸습니다.

```text
latest step 33:
  timing_s/step = 3795.7s
  timing_s/gen = 3387.2s
  num_turns/mean = 27.5
  response_length/mean = 30608
  partial_ratio = 0.363
```

따라서 지금은 "효율이 확실히 나빠졌다"보다,
"drop 개선은 됐지만 long-tail trajectory 비용과 request supply 부족이 여전히
지배적이라 기대한 만큼 util이 오르지 않았다"가 더 정확합니다.

### 0.4 다음 실험 우선순위

현재 상태에서 가장 먼저 분리해야 할 것은 `partial_rollout`보다 실제 phase
분포입니다. 지금 로그에는 `VERL_ROLLOUT_TRACE`가 꺼져 있어서, GPU all-zero window가
아래 중 어디에 해당하는지 완전히 분리할 수 없습니다.

```text
1. generate request가 아예 적게 들어감
2. generate request는 들어갔지만 SGLang/admission/server 내부에서 기다림
3. active trajectories가 tool/action/observe/prompt rebuild phase에 몰림
4. prompt group accumulator에서 completed attempts가 stranded되어 trainer가 굶음
```

권장 순서:

```text
Experiment A:
  same launcher settings
  VERL_ROLLOUT_TRACE=1
  short diagnostic run

관찰:
  rollout_phase prompt_build / remote_generate / tool_start / observe events
  GPU all-zero window와 phase event join
  실제 concurrent remote_generate 수
  remote_generate_ms 분포
```

이 실험은 학습 성능을 보려는 것이 아니라 phase를 분리하기 위한 짧은 진단 run입니다.
현재 로그만으로는 `agent.num_workers`를 먼저 올리는 것이 정확한 해결인지 확정할 수
없습니다.

실행 형태:

```bash
cd /NHNHOME/OSWorld
mkdir -p logs/nohup

VERL_ROLLOUT_TRACE=1 \
nohup bash WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh \
  > logs/nohup/hpt_rollout_trace_$(date +%Y%m%d_%H%M%S).log 2>&1 &

tail -f "$(ls -t logs/nohup/hpt_rollout_trace_*.log | head -n 1)"
```

동시에 1초 단위 rollout GPU util도 별도 파일로 남깁니다. 현재 4/4 구성에서는
rollout GPU가 4-7이므로 아래처럼 잡습니다.

```bash
GPU_LOG="logs/nohup/hpt_rollout_trace_gpu1s_$(date +%Y%m%d_%H%M%S).log"
while true; do
  date +%s%3N
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used \
    --format=csv,noheader,nounits
  echo ---
  sleep 1
done > "${GPU_LOG}" &
```

분석 기준:

```bash
python -m WebOSWorld.diagnostics.analyze_hpt_idle_windows \
  --log <hpt_rollout_trace_log> \
  --gpu-log <gpu1s_log> \
  --gpus 4,5,6,7 \
  --min-idle-seconds 20
```

같은 run의 rollout dump도 같이 요약합니다.

```bash
python -m WebOSWorld.diagnostics.summarize_rollout_dump \
  <rollout_data_dir>
```

여기서 `remote_generate_ms.count > 0`이어야 다음 분석이 의미 있습니다. 이 값이
여전히 전부 null이면 phase trace와 dump를 join하기 전에 generation timing 전달
경로부터 다시 확인해야 합니다.

필요하면 아주 짧은 heartbeat 진단만 추가합니다.

```text
VERL_ASYNC_SKD_TRACE=2
```

이 변수는 WebOSGym/HPT public switch로 쓰기에는 이름이 좋지 않지만, 현재 코드에서
SGLang `generate_iterator.__anext__()` 대기 중 5초 heartbeat를 찍는 경로는 이
변수에만 연결되어 있습니다. 따라서 원인 분리용 짧은 run에서는 현실적으로 같이 켤 수
있습니다. 장기 run 기본값으로 두지는 않습니다.

해석 기준:

```text
remote_generate_begin 있음
remote_generate_done 없음
all-zero window 지속
  -> remote_generate 내부 대기 또는 SGLang admission/scheduler 쪽 가능성 증가

remote_generate 자체가 거의 없음
all-zero window 동안 web_tool.action / image_decode / prompt_build events만 있음
  -> WebOSGym/action/observe/prompt rebuild phase 가능성 증가

remote_generate_done의 queue_time/prefill/inference_time 중 하나가 큼
  -> SGLang 내부 병목 쪽으로 분리

completed_attempt_storage/stranded_completed_attempts 증가
trainer queue는 비어 있음
  -> prompt-group accumulator / long-tail straggler 병목 강화
```

그 다음에 worker-only 실험을 봅니다.

```text
Experiment B:
  partial_rollout=True 유지
  max_inflight_prompt_groups=12 유지
  max_completed_prompt_groups=24 유지
  agent.num_workers=4 -> 8

관찰:
  rollout GPU all-zero fraction
  any/two-plus active GPU fraction
  timing_s/gen
  timing_s/step
  processing_time/avg,max
  stranded_completed_attempts
  WebOSGym timeout / allocate error
```

이 실험은 active attempt cap을 늘리지 않고 worker만 늘립니다. 따라서 SurfGym
allocator 압력을 크게 키우지 않으면서, "worker actor/event-loop shard 수가 request
supply density에 영향을 주는가"를 검증합니다. 다만 위 정정 때문에 이 실험은
"동시 trajectory 하드캡 4개를 8개로 늘린다"는 의미가 아닙니다.

그 다음에만 inflight를 늘립니다.

```text
Experiment C:
  agent.num_workers=8 유지
  max_inflight_prompt_groups=12 -> 16
  max_completed_prompt_groups=24 -> 32
```

`web_osgym_window_enable=True`는 여전히 사용하지 않습니다. 현재 로그의
`image_span_count`는 높지만, 기존 windowing path는 correctness 문제가 있으므로
이번 원인 분리 실험의 knob로 쓰지 않습니다.

## Historical 2026-06-25 addendum: trajectory scheduler 이후의 당시 결론

이 섹션은 `async_hpt.trajectory_scheduler.enabled=True` 구현 이후,
`hpt_pr451_resume_gs11_scheduler_20260625_032003` run을 관측한 결과를
반영합니다. 아래의 2026-06-19/20 분석은 여전히 stall episode를 이해하는 데
유용하지만, 현재 run에는 trajectory-level scheduler가 들어갔으므로 그대로
복붙해서 해석하면 안 됩니다.

### 0.0 2026-06-25 17:56 KST 최신 상태

현재 `hpt_pr451_resume_gs11_scheduler_20260625_032003` run은 더 이상 살아
있지 않습니다. 마지막 종료는 사용자 요청으로 프로세스를 내리면서 들어간
`SIGTERM`입니다. 즉 이번 종료 자체는 crash로 분류하지 않습니다.

```text
main process:
  not running

run log:
  logs/nohup/hpt_pr451_resume_gs11_scheduler_20260625_032003.log

rollout dump:
  logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_20260625_032003
```

저장된 checkpoint는 아래까지 확인됐습니다.

```text
checkpoint root:
  checkpoints/HPT_main/qwen35_9b_hpt_pr451_457_rows_444_tau_v1

latest_checkpointed_iteration.txt:
  25

saved checkpoints:
  global_step_5
  global_step_10
  global_step_11
  global_step_15
  global_step_20
  global_step_25
```

주의: 여기서 checkpoint 디렉터리의 `global_step_25`는 현재 fully-async/HPT
run에서의 trainer `training/global_step` 숫자와 1:1로 읽으면 안 됩니다. 현재
로그에서는 parameter version / checkpoint iteration으로 쓰이고 있습니다. 예를
들어 log에는 `current_param_version`과 `training/global_step`이 따로 찍힙니다.

종료 전 확인된 진행 상태:

```text
resume source:
  global_step_11

latest saved checkpoint:
  global_step_25
  saved around 2026-06-25 16:52 KST

latest parsed trainer global_steps line:
  global_steps=97
  local_trigger_step=4
  timestamp=16:16:50.930

latest parsed metrics summary:
  step=24
  training/global_step=96
  current_param_version=23
  active_tasks_size=72
  stranded_completed_attempts=20
  total_generated_samples=200
  dropped_stale_samples=0
  timeout_dropped_samples=1

progress bar:
  15/62
  about 24%
```

`global_step_25` checkpoint가 실제로 저장되어 있으므로, 위의 latest parsed metric
line은 "마지막 저장 지점"이 아니라 "현재 log parser가 잡은 마지막 full summary
line"으로 봐야 합니다. checkpoint 저장 이후에도 rollout log는 계속 증가했고,
rollout dump는 `105.jsonl`까지 확인됐습니다.

최종 상태:

```text
훈련은 global_step_25 checkpoint까지 저장됨
프로세스는 사용자 SIGTERM으로 종료됨
rollout dump jsonl은 60개까지 생성됨
drop log 기준 trajectory-scheduler group drop은 194개
그중 infra_abort drop은 193개
tail 직전까지 WebOSGym action과 GenerationAbort가 계속 찍힘
```

### 0.1 현재 실행 구성

현재 확인된 주요 설정:

```text
rollout.n = 6
trainer.n_gpus_per_node = 4
rollout.n_gpus_per_node = 4
async_hpt.trajectory_scheduler.enabled = True
async_training.max_inflight_prompt_groups = 12
async_training.max_completed_prompt_groups = 24
actor_rollout_ref.rollout.agent.num_workers = 4
SurfGym wavepool = 32 instances * 4 contexts = 128 contexts
```

따라서 현재 nominal 상한은:

```text
max active trajectory attempts
  = max_inflight_prompt_groups * rollout.n
  = 12 * 6
  = 72
```

하지만 이 `72`는 **GPU generation request 개수**가 아닙니다. 이것은
rollouter가 active 상태로 둘 수 있는 trajectory attempt 수명 전체의 상한입니다.
각 trajectory attempt 안에는 아래가 모두 포함됩니다.

```text
model generate        -> GPU 사용
tool/action parsing   -> CPU
SurfGym action        -> browser / HTTP / Playwright
screenshot/observe    -> browser / image / I/O
prompt rebuild        -> CPU / serialization
next model generate   -> GPU 사용
```

즉 active trajectory attempt가 많아도, 그 대부분이 non-generate phase에 있으면
rollout GPU util은 0이 될 수 있습니다.

### 0.2 `max_inflight_prompt_groups`와 `agent.num_workers`는 다른 층의 knob이다

주의: 이 2026-06-25 섹션은 당시 관측을 정리한 historical note입니다. 이후 확인한
Ray 2.55.1 계약상 async actor의 기본 `max_concurrency`는 `1000`입니다. 따라서 아래의
"agent.num_workers=4이면 실제 동시에 trajectory loop를 전진시키는 actor는 4개뿐"이라는
표현은 actor process 수에 대해서는 맞지만, 동시 async call 하드캡으로 읽으면
부정확합니다. 최신 해석은 문서 맨 위 2026-06-26 addendum을 우선합니다.

두 인자를 혼동하면 현재 util 문제를 잘못 읽게 됩니다.

```text
max_inflight_prompt_groups
  = rollouter가 동시에 살려 둘 prompt group 수

agent.num_workers
  = trajectory loop를 실제로 전진시키는 AgentLoopWorker Ray actor 수
```

HPT에서는 prompt group 하나가 `rollout.n`개의 trajectory attempt를 갖습니다.
따라서:

```text
max_inflight_prompt_groups * rollout.n
  = 전체 active trajectory attempt 상한
```

반면 `agent.num_workers`는 이 attempt들을 실제로 굴리는 실행자 수입니다.
현재 `agent.num_workers=4`이면 실제 `FullyAsyncAgentLoopWorker` actor도 4개만
뜹니다. 이 worker들은 round-robin으로 선택되어 다음 루프를 수행합니다.

```text
prompt 구성
-> SGLang generate 요청
-> tool call 파싱
-> SurfGym action
-> screenshot/observe
-> 다음 prompt 구성
```

따라서 현재 구조에서는:

```text
active attempt 상한 = 72
실제 agent-loop 실행자 = 4
rollout GPU = 4
```

입니다. `72`개의 attempt가 논리적으로 active일 수 있어도, 실제로 동시에
trajectory loop를 전진시키는 actor는 4개뿐입니다. 그리고 그 4개 worker 중
몇 개가 `SurfGym action`, `screenshot`, 긴 `TYPING`에 묶이면 SGLang으로 들어가는
새 generate request가 순간적으로 부족해질 수 있습니다.

정리:

```text
max_inflight_prompt_groups가 낮음
  -> worker/GPU에 줄 active attempt pool 자체가 부족

agent.num_workers가 낮음
  -> active attempt가 많아도 실제로 전진시키는 실행자가 부족

둘이 모두 낮거나 한쪽만 낮음
  -> SGLang request 공급이 sparse / bursty 해짐
```

### 0.3 2026-06-25 live observation

clean SurfGym 재기동 이후 `20260625_032003` run에서 확인한 점:

```text
Deadline exceeded / TIMEOUT / allocate 재발 없음
fatal summary = 0
trajectory summaries는 model_done으로 정상 생성
prompt group은 n=6 단위로 일부 완성됨
```

초기 60초 GPU/file/log 동시 샘플:

```text
rollout GPU 4개 중 하나라도 active: 44 / 60초
rollout GPU 4개가 모두 0:       16 / 60초
rollout GPU 평균 util:          20.1%
all-zero 샘플 중 최근 파일/로그 갱신 동반: 5 / 16
```

이후 2026-06-25 16:37 KST의 짧은 12-sample GPU 관측에서도 같은 burst
패턴이 유지됐습니다.

```text
rollout GPU4 mean util ~= 23.8%
rollout GPU5 mean util ~= 46.2%
rollout GPU6 mean util ~=  8.2%
rollout GPU7 mean util ~=  8.2%

12 samples 중:
  GPU4 nonzero = 3
  GPU5 nonzero = 6
  GPU6 nonzero = 1
  GPU7 nonzero = 1
```

해석:

- 현재 run은 이전 dirty SurfGym run처럼 allocate timeout으로 막힌 상태가 아닙니다.
- `all rollout GPUs == 0`인 순간에도 일부 trajectory 파일/로그는 갱신됩니다.
- 따라서 all-zero window 전체를 “시스템이 멈춤”으로 읽으면 안 됩니다.
- 당시에는 상당수가 GPU generation이 아니라 `action/observe/prompt rebuild` phase일
  가능성이 있어 보였습니다. 그러나 2026-06-26 live gateway stress 이후에는
  반복 `action/observe` 자체는 약한 후보로 낮춥니다. 성공한 세션의 action은
  32-way/72-way 모두 p90 약 1.5초 수준이었기 때문입니다.
- 그럼에도 util이 낮은 것은 사실이고, 이는 **SGLang request 공급 밀도 부족**이
  아직 남아 있다는 뜻입니다.
- 특정 GPU만 순간적으로 90~100%까지 튀는 구간도 있으므로, 문제는 capacity
  부족이라기보다 sparse/bursty request 공급과 replica 편중이 섞인 형태입니다.

### 0.4 현재 남은 비효율성의 가장 정확한 표현

trajectory scheduler의 원래 개선안은 여전히 타당한 지점이 있습니다.

기존 prompt-group path에서는 group 내부 `rollout.n`개 trajectory 중 5개가 먼저
끝나고 1개가 straggler가 되면, rollouter의 prompt-group active slot은 여전히
그 group 전체에 묶입니다. 이 경우 끝난 5개 trajectory가 차지하던 실행 여유를
rollouter가 직접 회수해서 새 trajectory로 채우기 어렵습니다.

trajectory scheduler는 이 문제를 아래처럼 바꾸려고 한 것입니다.

```text
traj A0 완료 -> attempt slot 반환 -> 새 traj B0 투입
traj A1 완료 -> attempt slot 반환 -> 새 traj C0 투입
...
traj A5는 계속 진행 중이어도 완료된 attempt 자리 자체는 refill 가능
```

이 개선 방향 자체는 맞습니다. 실제로 현재 monitor도:

```text
active_tasks_size = 72
```

를 거의 계속 유지합니다. 즉 attempt slot refill 자체는 동작합니다.

다만 이번 실험으로 분명해진 점은, 이것이 곧바로 GPU util과 trainer throughput
상승으로 전환되지는 않는다는 것입니다. 이유는 다음 두 가지입니다.

첫째, 기존 path도 group 하나를 worker에 넘긴 뒤 내부에서는 `rollout.n`개 row에
대해 `_run_raw_agent_loop(...)` task를 만들어 `asyncio.gather`로 동시에 돌립니다.
따라서 trajectory scheduler는 "처음으로 trajectory 병렬성을 만든 것"이 아니라,
straggler phase에서 끝난 attempt slot을 더 빨리 회수하려는 구조입니다.

둘째, trainer / HPT gate / queue 계약은 여전히 prompt group 단위입니다. 따라서
attempt slot은 refill되더라도, 학습에 들어가는 payload는 `rollout.n`개 attempt가
모두 모인 prompt group이어야 합니다.

현재 log의 핵심 수치:

```text
active_tasks_size mean = 72
stranded_completed_attempts mean ~= 20
```

즉 평균적으로 약 20개 attempt는 이미 끝났지만, 같은 prompt group의 sibling
attempt가 아직 끝나지 않아 trainer로 들어가지 못하고 있었습니다. 이것은
prompt-group barrier가 완전히 사라진 것이 아니라 accumulator 안으로 이동했음을
의미합니다.

또한 active slot은 trajectory attempt의 전체 수명을 기준으로 잡힙니다.

```text
trajectory attempt active
  != currently generating on GPU
```

따라서 현재 남은 병목은 아래와 같이 표현하는 것이 가장 정확합니다.

```text
trajectory scheduler로 끝난 attempt slot refill은 가능해짐
하지만 trainer가 먹는 단위는 여전히 완성된 prompt group
accumulator 안에 stranded completed attempt가 쌓임
active attempt slot은 여전히 end-to-end trajectory lifetime을 잡음
trajectory lifetime 안에는 non-GPU phase가 많음
agent.num_workers=4라 실제 loop 실행자도 적음
긴 TYPING / repeated click / observe / screenshot phase가 worker를 점유함
그 결과 SGLang generate request 공급이 sparse / bursty 해짐
=> rollout GPU 0% window가 여전히 발생
```

즉 현재 문제는 더 이상 단순히 “prompt group 6개가 모두 끝날 때까지 기다린다”만
으로는 설명되지 않습니다. 이제는:

```text
1. active attempt cap
2. AgentLoopWorker 수
3. trajectory 내부 non-generate phase
4. SurfGym context/CPU/Playwright 처리량
5. SGLang request 공급 밀도
```

가 함께 만드는 병목으로 봐야 합니다.

### 0.4a sync abort와 partial rollout resume의 현재 연결 상태

이번 run에서 `infra_abort`는 원인이라기보다 **증상 라벨**로 봐야 합니다. 더
정확한 체인은 아래입니다.

```text
trainer가 parameter sync 조건에 도달
-> CheckpointEngineManager.update_weights()
-> rollout replicas abort_all_requests()
-> SGLang pause_generation(mode="abort")
-> in-flight generate가 TokenOutput.stop_reason="abort"로 반환
-> WebOSGym loop가 GenerationAbort / infra_abort marker 기록
-> HPT trajectory scheduler가 해당 prompt group을 HPT gate / queue put 전에 drop
```

코드 기준으로 이 경로는 실제로 연결되어 있습니다.

```text
verl/checkpoint_engine/base.py
  CheckpointEngineManager.update_weights()
    await asyncio.gather(*[r.abort_all_requests() for r in self.replicas])
    ...
    await asyncio.gather(*[r.resume_generation() for r in self.replicas])

verl/workers/rollout/sglang_rollout/async_sglang_server.py
  abort_all_requests()
    pause_generation(PauseGenerationReqInput(mode="abort"))
  resume_generation()
    continue_generation(ContinueGenerationReqInput())
```

주의할 점은 여기서 말하는 `resume_generation()`이 **개별 trajectory의 중단된
generation을 이어서 완성한다는 뜻이 아니라는 것**입니다. 이것은 SGLang 서버를
sync 후 다시 진행 가능한 상태로 푸는 server-level resume입니다.

개별 sample/trajectory 관점의 이어서 생성 기능은 별도로 존재합니다.

```text
verl/experimental/fully_async_policy/agent_loop/agent_loop.py
  FullyAsyncLLMServerManager.generate()
    output.stop_reason in {"abort", "aborted"}
    and async_training.partial_rollout=True
    -> prompt_ids + already_generated_token_ids로 다시 generate
```

즉 `partial_rollout=True`일 때는 abort된 generation을 같은 request 흐름 안에서
이어붙여 AgentLoop 바깥에서는 interrupt가 덜 보이게 만들 수 있습니다.

과거 HPT trajectory scheduler run에서는 이 경로를 쓰지 않았습니다. 당시 launcher는
`async_training.partial_rollout=False`였고, validation도 trajectory scheduler와
partial rollout 조합을 막았습니다. 이후 HPT-compatible partial rollout recovery를
구현하면서 이 제한은 제거했습니다.

따라서 "이어서 생성하는 기능이 남아 있지 않은가?"에 대한 현재 결론은 다음입니다.

```text
기능은 남아 있음:
  FullyAsyncLLMServerManager.generate()의 partial rollout loop

plain fully async RL profile에서는 사용 가능:
  일반 RL launcher는 partial_rollout=True 계열로 운용 가능

현재 HPT trajectory scheduler profile에서는 사용 중:
  launcher가 partial_rollout=True
  abort 후 이어붙인 response_ids / response_mask / response_logprobs 정합성을 검증
  최종 abort만 infra abort로 drop

server resume은 연결되어 있음:
  update_weights() 후 SGLang continue_generation() 호출

하지만 server resume은 sample-level retry가 아님:
  이미 abort로 반환된 HPT attempt/group을 복구하지 않음
```

이전 run의 193개 `infra_abort` drop은 "모델이 이상하게 끝났다"거나 "HPT gate가
임의로 버렸다"로 읽으면 안 됩니다. 가장 강한 원인 후보는 parameter sync가 active
generation을 abort시키고, 당시 HPT profile이 그 abort를 sample-level로 이어서
생성하지 않는 구조였습니다.

현재는 Option B를 구현한 상태입니다. 그래서 sync abort로 인한 group drop은 줄일
수 있지만, recovered trajectory가 끝까지 살아남으면서 장문/반복 tail을 더 오래
물고 갈 수 있습니다. 따라서 다음 단계의 관심사는 "partial rollout을 켤 수 있는가"가
아니라 "recovery로 살아난 장문 trajectory가 전체 throughput을 얼마나 붙잡는가"입니다.

선택지는 다음처럼 읽어야 합니다.

```text
Option A. sync-safe drain / defer
  sync 시 active SGLang request를 abort/drop하지 않도록 update_weights 진입 조건을
  조정한다.

Option B. HPT-compatible partial rollout
  trajectory scheduler가 partial rollout resume을 지원하도록 request metadata,
  generated-token append, multimodal context, HPT route/drop semantics를 검증한다.
  현재는 이 경로를 구현해 사용 중이다.
```

현재 문서의 util 분석에서는 Option A가 sync stall 자체를 줄이는 직접 원인 제거에
가깝고, Option B는 drop 손실을 줄이는 대신 long-tail lifetime을 늘릴 수 있는 구조
개선으로 분류합니다.

### 0.5 다음 run 설계 원칙

다음 run에서 건드릴 수 있는 knob은 크게 세 가지입니다.

```text
1. rollout GPU 수 확대
2. max_inflight_prompt_groups 확대
3. agent.num_workers 확대
```

하지만 세 개를 한 번에 크게 올리면 원인 분리가 안 됩니다.

이번 `20260625_032003` run 이후에는 특히 아래를 주의해야 합니다.

```text
active_tasks_size=72가 이미 꽉 차 있음
max_completed_prompt_groups / stale drop은 병목으로 보이지 않음
completed_attempt_storage도 cap에 닿지 않음
rollout GPU 4개가 지속적으로 바쁘지 않음
```

따라서 "rollout GPU를 늘리면 바로 해결"이나 "inflight만 올리면 바로 해결"로
읽으면 안 됩니다. 먼저 `agent.num_workers`와 `max_inflight_prompt_groups`를
분리해서 확인해야 합니다.

#### Candidate A0. worker-only 원인 분리 run

checkpoint `world_size_4`를 그대로 resume하려면 먼저 trainer/rollout GPU 배분과
inflight를 유지하고, worker 수만 올리는 것이 가장 깨끗합니다.

```text
trainer.n_gpus_per_node = 4
rollout.n_gpus_per_node = 4
rollout.n = 6
agent.num_workers = 8
max_inflight_prompt_groups = 12
max_completed_prompt_groups = 24
```

효과:

```text
max active attempts = 12 * 6 = 72
agent workers = 4 -> 8
SurfGym context pressure는 현재와 거의 동일한 상한
world_size_4 checkpoint resume 가능
```

이 run의 질문:

```text
현재 scheduler가 만든 one-row attempt call을 AgentLoopWorker 4개가 충분히
전진시키지 못해서 sparse generation supply가 생기는가?
```

이 경우 성공 기준은 GPU util만이 아니라:

```text
complete prompt group/hour 증가
Loop collection wait 감소
stranded_completed_attempts 감소 또는 최소한 악화 없음
drop/abort 증가 없음
```

입니다.

#### Candidate A1. worker + inflight 확대 run

checkpoint `world_size_4`를 그대로 resume하려면 먼저 trainer/rollout GPU 배분을
유지하고 scheduling/worker 쪽만 올리는 것이 가장 안전합니다.

```text
trainer.n_gpus_per_node = 4
rollout.n_gpus_per_node = 4
rollout.n = 6
agent.num_workers = 8
max_inflight_prompt_groups = 16
max_completed_prompt_groups = 32
```

효과:

```text
max active attempts = 16 * 6 = 96
agent workers = 4 -> 8
SurfGym context capacity 128보다 낮음
world_size_4 checkpoint resume 가능
```

이 run은 A0에서 worker 수 증가가 안정적이었을 때만 다음으로 봅니다. 여기서의
질문은:

```text
worker 수를 늘려도 GPU supply가 부족하면,
attempt pool 자체를 72 -> 96으로 늘리는 것이 complete group/hour를 늘리는가?
```

입니다.

`max_completed_prompt_groups=32`는 안전 여유를 주지만, 현재 log 기준으로는
핵심 병목으로 보이지 않습니다. 따라서 A1에서 우선 중요한 변수는
`max_inflight_prompt_groups=16`입니다.

#### Candidate B. rollout 확대 run

`6 rollout / 2 trainer`는 자원 배분 관점에서는 여전히 생각해 볼 수 있습니다.
하지만 최신 관측 이후에는 우선순위가 내려갔습니다. 이유는 현재 4 rollout GPU도
지속적으로 바쁘지 않았기 때문입니다.

즉 현재 병목은:

```text
rollout GPU 수가 부족하다
```

보다는:

```text
rollout GPU에 generate request를 지속적으로 공급하지 못한다
```

쪽에 더 가깝습니다. 이 상태에서 6 rollout GPU로 늘리면, request supply가 그대로일
경우 놀고 있는 GPU가 더 늘어날 수 있습니다.

다만 현재 저장된 HPT checkpoints는 `global_step_11`뿐 아니라 최신
`global_step_25`까지 모두 `world_size_4` shard입니다.

```text
model_world_size_4_rank_0.pt ... rank_3.pt
optim_world_size_4_rank_0.pt ... rank_3.pt
actor_rollout_ref.actor.veomni.ulysses_parallel_size = 4
```

따라서 `trainer.n_gpus_per_node=2`로 바꾸면서 이 checkpoint를 그대로 resume하면
model/optimizer shard와 `ulysses_parallel_size`가 맞지 않을 가능성이 큽니다.
6/2는 merged HF actor weight 기반 새 run 또는 checkpoint re-shard 경로를 마련한
뒤 실험하는 편이 맞습니다.

가능한 6/2 실험 설정:

```text
trainer.n_gpus_per_node = 2
rollout.n_gpus_per_node = 6
actor_rollout_ref.actor.veomni.ulysses_parallel_size = 2
rollout.n = 6
agent.num_workers = 12
max_inflight_prompt_groups = 18
max_completed_prompt_groups = 36
```

효과:

```text
max active attempts = 18 * 6 = 108
rollout GPU당 prompt group 비율 = 18 / 6 = 3
현재 12 / 4 = 3과 동일
SurfGym context capacity 128보다 낮음
```

#### Candidate C. 공격적 run

Candidate A0/A1, 그리고 필요 시 Candidate B가 안정적일 때만 고려합니다.

```text
agent.num_workers = 12 또는 16
max_inflight_prompt_groups = 20
max_completed_prompt_groups = 40
```

이 경우:

```text
max active attempts = 20 * 6 = 120
```

SurfGym context capacity 128에 가까워지므로 allocate timeout, RAM, Playwright I/O
지연 재발 여부를 반드시 봐야 합니다.

현재 지식으로는 C를 바로 실행하면 원인 분리가 어렵습니다. 특히
`stranded_completed_attempts`가 이미 평균 20개 수준이므로, inflight를 크게
올리면 partial group storage와 sync-time drop 손실이 더 커질 수 있습니다.

### 0.6 다음 run 평가 기준

GPU util만 보면 안 됩니다. 다음 지표를 같이 봐야 합니다.

```text
rollout GPU 평균 util / active fraction
완성 prompt group per hour
first Loop collection completed까지 걸린 시간
trainer update/backprop 진입 여부
Deadline exceeded / allocate timeout 재발 여부
fatal summary 수
staleness pause 빈도
RAM / Ray object store 증가
긴 TYPING / no-op loop 빈도
```

성공 기준:

```text
complete prompt group 생성 속도 증가
trainer step 도달 시간 감소
fatal/timeout 증가 없음
rollout GPU util active fraction 증가
```

실패 기준:

```text
SurfGym allocate timeout 재발
Ray object store/RAM 급증
fatal summary 증가
trainer queue starvation 악화
긴 no-op trajectory 증가
```

## 1. 절대 다시 혼동하지 말 것

### A. `active_tasks_size > 0` != 실제 GPU generation 개수 > 0

주의: 이 설명은 trajectory scheduler 이전 run과 현재 run을 구분해서 읽어야 합니다.

trajectory scheduler 이전에는 `fully_async_rollouter.py`의 active task가 prompt group
단위였고, 각 active task 내부가 `rollout.n=8` trajectory를 끝까지 기다렸습니다.

trajectory scheduler 이후에는 prompt group을 `rollout.n`개의 trajectory attempt로
쪼개서 active task로 제출합니다. 하지만 여전히 active task는 “GPU generation 중인
request”가 아니라 **trajectory attempt의 전체 수명**입니다.

따라서 attempt가 `tool/action`, `screenshot`, `prompt rebuild`, `parse error retry`,
`next turn 준비` 상태여도 active slot은 계속 점유됩니다.

즉 `active_tasks_size > 0` 또는 `max active attempts = 72`는
“GPU generation이 그만큼 돌고 있다”는 뜻이 아닙니다.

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

현재 선택한 launcher 완화는 1번만 적용합니다.

```text
actor_rollout_ref.rollout.multi_turn.max_assistant_response_tokens = 4096
```

의도적으로 아래 값은 유지합니다.

```text
data.max_response_length = 51200
max_user_turns = 36
max_assistant_turns = 36
```

이유는 total response cap이나 turn cap을 낮추면 straggler만 자르기보다 정상적인
탐색 horizon까지 줄일 위험이 크기 때문입니다. `4096` per-turn cap은 최신 run의
single-turn token tail만 겨냥하는 가장 국소적인 인자 변경입니다.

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

과거 HPT trajectory scheduler profile에서는 이 flag를 단순히 켤 수 없었습니다.
현재는 HPT-compatible recovery를 구현했고 launcher에서도 `partial_rollout=True`를
사용합니다. 따라서 이 항목은 더 이상 "켜면 되는가"의 문제가 아니라, 켠 뒤에 생기는
throughput tradeoff를 보는 항목입니다.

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
