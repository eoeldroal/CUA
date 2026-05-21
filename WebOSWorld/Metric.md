# Async SKD Metric Guide

이 문서는 `WebOSWorld/run_qwen35_math_async_skd_tool_fsdp.sh` 기준으로 이번 작업에서 추가한 메트릭과 로그를 정리한 것이다.

범위는 아래 두 가지다.

- `wandb` / console 에 올라가는 수치 메트릭
- `SKD_LOG_DIR` 아래에 남는 JSONL 파일 로그

기본 로그 경로는 아래와 같다.

```bash
SKD_LOG_DIR=/NHNHOME/OSWorld/checkpoints/verl_async_skd_qwen35_math_tool_fsdp/qwen35_9b_to_27b_async_skd_tool/skd_logs
```


## 1. 이번에 추가한 wandb / console 메트릭

### 1.1 `actor/entropy`

- 의미: actor forward에서 이미 계산된 response 구간 entropy의 집계값
- 계산 위치: pure supervised SKD early-return branch
- 용도: loss에 넣지 않고, 순수 관측용으로만 사용
- 전제:
  - `actor_rollout_ref.actor.calculate_entropy=True`
  - 현재 run이 pure supervised SKD shortcut 경로여도 정상 기록됨

해석:

- 값이 높다: 현재 actor 분포가 더 퍼져 있다
- 값이 낮다: 현재 actor 분포가 더 뾰족하다
- 이 값만으로 SKD 품질을 직접 판단하면 안 된다
- 반드시 아래의 replacement 계열 메트릭과 같이 봐야 한다


### 1.2 `agent_loop/skd/*`

이 prefix는 샘플 단위 SKD 진행 결과를 step 단위로 모아 집계한 것이다.

#### 카운트 계열

- `agent_loop/skd/accept_count/mean|min|max|sum`
  - teacher 검증을 통과한 토큰 수
- `agent_loop/skd/reject_count/mean|min|max|sum`
  - teacher replacement가 발생한 토큰 수
  - 현재 구현에서는 chunk당 첫 rejection에서 검증이 멈추므로, 실질적으로 chunk당 `0` 또는 `1`
- `agent_loop/skd/chunk_count/mean|min|max|sum`
  - 샘플당 검증 chunk 수
- `agent_loop/skd/verified_token_count/mean|min|max|sum`
  - 샘플당 teacher 검증을 거친 총 토큰 수
  - 정의: `accept_count + reject_count`

#### 시간 계열

- `agent_loop/skd/student_gen_ms/mean|min|max`
  - student가 chunk를 생성하는 데 쓴 시간
- `agent_loop/skd/teacher_verify_ms/mean|min|max`
  - teacher top-k 검증에 쓴 시간
- `agent_loop/skd/sample_elapsed_ms/mean|min|max`
  - 샘플 전체의 SKD loop 경과 시간

#### 비율 계열

- `agent_loop/skd/accept_rate/mean|min|max`
  - 샘플별 `accept_count / verified_token_count`
- `agent_loop/skd/reject_rate/mean|min|max`
  - 샘플별 `reject_count / verified_token_count`
- `agent_loop/skd/chunk_replace_rate/mean|min|max`
  - 샘플별 `reject_count / chunk_count`
  - 현재 구현에서는 "chunk replacement가 얼마나 자주 났는가"로 보면 된다
- `agent_loop/skd/tokens_per_chunk/mean|min|max`
  - 샘플별 `final assistant response token count / chunk_count`

#### 가중 집계 계열

- `agent_loop/skd/accept_rate_weighted`
  - 전체 step 기준 `sum(accept_count) / sum(verified_token_count)`
- `agent_loop/skd/reject_rate_weighted`
  - 전체 step 기준 `sum(reject_count) / sum(verified_token_count)`
- `agent_loop/skd/chunk_replace_rate_weighted`
  - 전체 step 기준 `sum(reject_count) / sum(chunk_count)`

중요:

- `*_weighted` 를 먼저 본다
- `mean` 은 짧은 샘플과 긴 샘플을 같은 비중으로 평균내므로, 분포 감은 좋지만 전체 replacement 비율의 대표값으로 쓰기엔 약하다
- 운영 판단용 주 지표는 아래 세 개다

```text
agent_loop/skd/reject_rate_weighted
agent_loop/skd/chunk_replace_rate_weighted
actor/entropy
```


## 2. 어떻게 읽어야 하는가

### 2.1 가장 먼저 볼 것

1. `agent_loop/skd/reject_rate_weighted`
2. `agent_loop/skd/chunk_replace_rate_weighted`
3. `agent_loop/skd/student_gen_ms/mean`
4. `agent_loop/skd/teacher_verify_ms/mean`
5. `actor/entropy`

이 순서로 보면 된다.

핵심 해석:

- `reject_rate_weighted` 상승
  - teacher가 student 토큰을 더 자주 거절하고 있다는 뜻
- `chunk_replace_rate_weighted` 상승
  - chunk 단위 replacement가 더 자주 발생하고 있다는 뜻
- `teacher_verify_ms/mean` 상승
  - teacher 검증 병목이 커지고 있다는 뜻
- `actor/entropy` 하락 + `reject_rate_weighted` 상승
  - student 분포는 더 뾰족해지는데 teacher 기준과는 더 어긋날 수 있다
- `actor/entropy` 상승 + `reject_rate_weighted` 하락
  - 분포가 넓어졌지만 teacher 기준과 충돌은 줄어드는 상태일 수 있다


### 2.2 weighted 와 mean 이 갈릴 때

예:

- `reject_rate/mean` 은 낮은데
- `reject_rate_weighted` 는 높다

이 경우는 긴 샘플에서 replacement가 몰린 것이다.

반대로:

- `reject_rate/mean` 은 높은데
- `reject_rate_weighted` 는 낮다

이 경우는 짧은 샘플 여러 개에서만 replacement가 자주 났을 가능성이 높다.


### 2.3 시간 메트릭을 같이 보는 이유

replacement 비율만 보면 안 된다.

- `teacher_verify_ms/mean` 이 같이 오르면
  - replacement 증가가 teacher 검증 비용 증가와 같이 오고 있는지 확인할 수 있다
- `sample_elapsed_ms/mean` 이 오르는데
  - `student_gen_ms/mean` 보다 `teacher_verify_ms/mean` 쪽이 더 가파르면
  - 병목은 student 생성보다 teacher 검증 쪽일 가능성이 크다


## 3. 파일 로그

현재 실행 스크립트는 아래 세 파일 로그를 켠다.

```bash
${SKD_LOG_DIR}/async_skd_events.jsonl
${SKD_LOG_DIR}/async_skd_chunk_live.jsonl
${SKD_LOG_DIR}/async_skd_turns.jsonl
```


### 3.1 `async_skd_events.jsonl`

구조화 이벤트 로그다. replacement 분석의 기준 파일로 본다.

중요 이벤트:

- `teacher_verify_request`
  - teacher 검증 직전의 student chunk 요청
- `teacher_replacement`
  - teacher가 student token을 대체한 순간
- `chunk_commit`
  - 최종적으로 확정된 chunk

`teacher_replacement` 에서 꼭 볼 필드:

- `chunk_idx`
- `rejection_pos`
- `rows`
  - `student_token_id`
  - `teacher_top_ids`
  - `final_token_id`
  - `replaced`
- `raw_chunk_text`
  - replacement 전 student chunk text
- `verified_chunk_text`
  - replacement 후 확정된 chunk text
- `turn_text_tail_before`
  - replacement 직전 turn tail
- `turn_text_tail_after`
  - replacement 직후 turn tail
- `teacher_replacement_token_id`
- `teacher_replacement_token_text`

즉, 이 이벤트 하나로 아래를 모두 확인할 수 있다.

- student가 originally 무엇을 냈는지
- teacher top-k 안에 무엇이 있었는지
- 최종적으로 어느 token으로 바뀌었는지
- 그 결과 turn tail이 어떻게 바뀌었는지

예시:

```bash
jq 'select(.event=="teacher_replacement") |
    {sample_id, chunk_idx, rejection_pos, raw_chunk_text, verified_chunk_text,
     teacher_replacement_token_id, teacher_replacement_token_text, rows}' \
  "${SKD_LOG_DIR}/async_skd_events.jsonl"
```


### 3.2 `async_skd_chunk_live.jsonl`

chunk commit 직후의 빠른 추적용 로그다. `tail -f` 하기 좋다.

핵심 필드:

- `chunk_idx`
- `student_ms`
- `teacher_ms`
- `accepted`
- `rejected`
- `new_tokens`
- `response_len`
- `raw_text_tail`
- `verified_text_tail`
- `eos_in_new_tokens`

용도:

- 학습 중 실시간으로 replacement가 늘고 있는지 보기
- chunk tail이 어떻게 변하는지 빠르게 보기

예시:

```bash
tail -f "${SKD_LOG_DIR}/async_skd_chunk_live.jsonl" | jq
```


### 3.3 `async_skd_turns.jsonl`

assistant turn 단위 결정 로그다.

핵심 필드:

- `assistant_turn`
- `response_start`
- `response_end`
- `response_token_count`
- `parse_status`
- `tool_exec_status`
- `mask_decision`
- `termination_reason`
- `turn_mask_before`
- `turn_mask_after`
- `verified_text_tail`

용도:

- tool-call parsing / execution / masking 이 replacement 이후 turn 처리와 어떻게 연결되는지 보기
- 특정 turn 이 왜 잘렸는지, 왜 mask가 바뀌었는지 추적하기

예시:

```bash
jq 'select(.event=="assistant_turn_decision") |
    {request_id, assistant_turn, parse_status, tool_exec_status,
     mask_decision, termination_reason, verified_text_tail}' \
  "${SKD_LOG_DIR}/async_skd_turns.jsonl"
```


## 4. 실제 분석 순서

권장 순서는 아래와 같다.

1. wandb 에서 `reject_rate_weighted`, `chunk_replace_rate_weighted`, `actor/entropy` 추세를 본다
2. 특정 step 근처에서 이상치가 보이면 `async_skd_chunk_live.jsonl` 로 어떤 chunk에서 흔들렸는지 본다
3. 그 chunk의 `teacher_replacement` 이벤트를 `async_skd_events.jsonl` 에서 찾아
   - replacement 전 token / text
   - teacher top-k
   - replacement 후 token / text
   를 확인한다
4. 마지막으로 `async_skd_turns.jsonl` 에서 그 replacement가 turn-level masking / termination에 어떤 영향을 줬는지 본다


## 5. 같이 보면 좋은 기존 메트릭

아래는 이번 작업에서 새로 추가한 것은 아니지만, 같이 보면 해석이 쉬워진다.

- `async_skd/lookahead_started_count`
- `async_skd/lookahead_promoted_count`
- `async_skd/lookahead_promote_rate`
- `async_skd/worker_active_max`
- `async_skd/teacher_pinned_carryover_count`
- `async_skd/teacher_fallback_carryover_count`

권장 해석:

- `lookahead_promote_rate` 하락 + `teacher_verify_ms/mean` 상승
  - prefetch는 많이 시작하지만 실제 승격은 잘 안 되는 상태일 수 있다
- `teacher_fallback_carryover_count` 상승
  - sticky carryover pinning이 잘 안 먹고 fallback이 늘고 있다는 뜻이다


## 6. 빠른 체크리스트

run 하나를 볼 때 최소한 아래는 같이 확인한다.

- `actor/entropy`
- `agent_loop/skd/reject_rate_weighted`
- `agent_loop/skd/chunk_replace_rate_weighted`
- `agent_loop/skd/student_gen_ms/mean`
- `agent_loop/skd/teacher_verify_ms/mean`
- `async_skd/lookahead_promote_rate`
- `async_skd/teacher_fallback_carryover_count`

그리고 replacement 사례 하나는 반드시 `async_skd_events.jsonl` 에서 직접 확인한다.
