# WebOSWorld Tau* Collection Plan

## Purpose

이 문서는 WebOSWorld HPT용 `tau*` 데이터셋을 어떻게 만들고 검증할지 정리한다. 목적은 학습 성능 주장보다, 기존 fully async WebOSWorld RL path 위에서 아래 경로가 실제 run 수준으로 동작하도록 만드는 것이다.

```text
RL parquet row
  -> prompt_uid / optional tau_messages
  -> HPT route decision
  -> tau* lookup
  -> SFT materialization
  -> mixed RL/SFT batch assembly
  -> actor update
```

합성 대상은 `tau*`만이다. RL prompt, `task_id`, WebOSGym environment 설정, `tools_kwargs`, reward contract는 기존 `data/webgym_rl` parquet row를 그대로 재사용한다.

## Dataset Contract

최종 HPT dataset은 기존 RL row에 HPT용 필드를 덧붙인 unified parquet이다.

```text
source RL row:
  prompt
  agent_name
  reward_model
  extra_info.tools_kwargs.web_osgym.create_kwargs.task_id
  ...

HPT row:
  all source RL fields unchanged
  prompt_uid
  tau_messages            # JSON string or null
```

`prompt_uid`는 prompt-level source id다. veRL runtime의 `uid`와 다르며, advantage grouping이나 balance에는 쓰지 않는다.

```text
prompt_uid = "webgym:tau-smoke:{split}:{task_id}:{row_index}"
```

`tau_messages=None`은 failure가 아니다. SFT route가 선택됐지만 해당 row에 `tau*`가 없을 때, warning/metric을 남기고 기존 RL rollout으로 fallback하는 경로를 검증하기 위한 row다.

`tau_messages`는 pyarrow nested column이 아니라 JSON string column으로 저장한다. Mixed `content` shape와 structured `tool_calls.function.arguments` 때문에 nested schema가 깨지기 쉽고, 현재 `HptTauStore.from_parquet()`가 JSON string을 decode하며 null/empty 값을 missing tau로 처리한다.

현재 source RL parquet/task file 관계:

```text
source RL parquet:
  /NHNHOME/OSWorld/data/webgym_rl/train.parquet
  647 spreadsheet tasks

matching Surfgym task file:
  /NHNHOME/OSWorld/surfgym/packages/surfgym-task/src/surfgym_task/data/spreadsheet/out/augmented.jsonl
```

Collection이나 HPT smoke 전에 `surfgym/scripts/config.json`의 `task_file_path`를 기준으로 실제 서버가 사용할 task file을 resolve하고, HPT parquet의 모든 `task_id`가 그 task file 안에 있는지 확인한다. `config.json`만 맞고 서버가 오래된 config로 떠 있을 수 있으므로, 가능하면 gateway/wavepool process command line도 같이 확인한다.

## Teacher Provider

Teacher는 Qwen 계열 안에서 student와 가까운 분포를 유지한다. GPT/Claude 같은 더 먼 계열보다 Qwen teacher가 reasoning style, tool-call formatting, action granularity, failure recovery pattern 측면에서 student가 안정적으로 흡수하기 쉽다.

Provider 방향은 2026-06-15에 다시 바뀌었다. Local SGLang은 비용 절감을 위해 시도했지만, Qwen3.5-397B-A17B-NVFP4 multimodal image preprocessing OOM과 운영 복잡도가 커서 현재 기본 수집 경로에서 내린다. 현재 기본 방향은 DashScope/Alibaba Cloud Model Studio의 token-plan endpoint에서 `qwen3.7-plus`를 사용하고, 기존 collector가 이미 쓰는 OpenAI-compatible Chat Completions client를 재사용하는 것이다.

```text
historical provider:
  DashScope workspace endpoint
  model = qwen3.7-max-2026-06-08
  worked, but cost/quota became painful

on-hold experiment:
  local SGLang OpenAI-compatible endpoint
  model = nvidia/Qwen3.5-397B-A17B-NVFP4
  useful smoke results, but multimodal OOM/ops complexity was too high

current provider:
  DashScope token-plan endpoint
  base_url = https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
  model = qwen3.7-plus
  reasoning_content, multimodal screenshot input, and tool_calls verified

unchanged:
  messages + tools request shape
  assistant reasoning_content/content/tool_calls capture
  WebOSGym action execution
  stored tau_messages schema
  HPT materialization validation
```

Current DashScope token-plan client shape:

```python
from openai import OpenAI

client = OpenAI(
    api_key=api_key_from_env_file,
    base_url="https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
)
```

Local SGLang client shape, retained only as an on-hold fallback:

```python
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://127.0.0.1:30000/v1",
)
```

Tau collector provider mode is explicit:

```text
--provider dashscope:
  api_key = DASHSCOPE_API_KEY / DASHSCAPE_API_KEY / --api-key
  extra_body = {"enable_thinking": True, "preserve_thinking": True}

--provider sglang:
  api_key = "EMPTY" unless --api-key is explicitly provided
  extra_body = {"chat_template_kwargs": {"enable_thinking": True}}
```

Do not send the DashScope root-level `enable_thinking` / `preserve_thinking` contract to local SGLang. Local SGLang consumes thinking control through `chat_template_kwargs.enable_thinking`; root-level DashScope fields are not part of the SGLang request contract.

Provider defaults are implemented in `WebOSWorld/tau/teacher_client.py`.

```text
dashscope default:
  --provider dashscope
  --base-url https://ws-u5nflb1ueww7lqaw.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
  --model qwen3.7-max-2026-06-08

current explicit DashScope override:
  --provider dashscope
  --base-url https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
  --model qwen3.7-plus

sglang default:
  --provider sglang
  --base-url http://127.0.0.1:30000/v1
  --model nvidia/Qwen3.5-397B-A17B-NVFP4
```

Use explicit overrides when the endpoint or model name is intentionally different. Current tau* collection must use the token-plan `base_url` and `qwen3.7-plus` override; do not silently fall back to the old workspace `qwen3.7-max` default. Local SGLang should not depend on `.env`; it uses `api_key="EMPTY"` unless `--api-key` is deliberately provided.

The local checkpoint is stored under:

```text
/NHNHOME/OSWorld/checkpoints/Qwen3.5-397B-A17B-NVFP4
```

When launching SGLang from this local path, set `--served-model-name nvidia/Qwen3.5-397B-A17B-NVFP4` so the OpenAI-compatible client can keep using the provider default model id.

현재 local hardware:

```text
8 x NVIDIA B200, 183359 MiB each
2.2 TiB host RAM
driver 580.95.05
```

The stable local baseline is now cookbook-aligned TP=4/DP=2. NVIDIA's model card and the SGLang Qwen3.5 cookbook both use TP=4 as the B200 NVFP4 baseline. This does not mean "avoid parallelism"; it means one Qwen3.5 NVFP4 replica should use the validated TP=4 shard size, and the 8-GPU node should scale throughput with two replicas. TP=2/DP=4 is a later experiment, not the default tau* collection profile.

SGLang documentation recommends SMG/router-based DP for production-grade data parallel routing. However, the current `VLMeval` environment has `sglang==0.5.12` and `sglang-router==0.3.2`, and `python -m sglang_router.launch_server --help` fails with `ImportError: cannot import name 'is_port_available' from 'sglang.srt.utils'`. Therefore, the immediate run keeps native `--data-parallel-size 2`; moving to SMG requires first fixing the local package version mismatch.

The baseline intentionally avoids MTP/speculative decoding. Do not set `SGLANG_ENABLE_SPEC_V2`; do not pass any `--speculative-*` flags. For B200 NVFP4, follow the current SGLang Qwen3.5 cookbook profile instead of hand-picking generic Triton backend flags.

Important SGLang behavior: for Qwen3.5 MoE families on SM90/SM100 with TP>1, local SGLang 0.5.12 can auto-enable FlashInfer allreduce fusion. Do not disable allreduce/custom allreduce in the baseline. If the cookbook-aligned run still reproduces NCCL allreduce failure, then disable these as a targeted A/B diagnostic, one switch at a time.

Operational note from 2026-06-15: the slow `Multi-thread loading shards` stage is checkpoint loading, not inference. The local checkpoint has 11 safetensors shards, most around 25GB, stored on `/NHNHOME/OSWorld` Lustre. GPU utilization can remain near 0% during this stage because the bottleneck is filesystem/CPU loader work, not GPU forward. Loader tuning is optional; do not mix it into the baseline command unless startup time itself becomes the target.

Parser choice is Qwen3.5-specific, not copied from Qwen3-VL or Qwen3-Coder model assumptions. The teacher model is `nvidia/Qwen3.5-397B-A17B-NVFP4`. `--reasoning-parser qwen3` is the SGLang parser for Qwen3/Qwen3.5 thinking traces. For tool calls, use `--tool-call-parser qwen3_coder` because this is the SGLang parser name used by Qwen3.5 deployment examples; it does not mean the served model is Qwen3-Coder. The local SGLang install also accepts `qwen`, but that maps to the Qwen2.5/Qwen3 JSON `<tool_call>` detector. Do not use deprecated `qwen25`; SGLang rewrites it to `qwen`.

Reasoning은 제거하지 않는다. DashScope에서는 `extra_body={"enable_thinking": True, "preserve_thinking": True}`로 보존을 요청했다. Local SGLang에서는 response shape가 server version에 따라 달라질 수 있으므로 아래 순서로 처리한다.

```text
1. message.reasoning_content가 있으면 그대로 저장
2. 없고 message.content에 <think>...</think>가 있으면 compatibility path로 보존
3. 둘 다 없으면 candidate를 reject하거나 no-reasoning candidate로 별도 표시
```

## Advisor-Assisted Residual Collection

Hard-tail spreadsheet tasks may need a stronger model than `qwen3.7-plus` to escape repeated local failures. The preferred rescue direction is not to replace the teacher with Claude/Opus, but to let Opus review the trajectory and advise Qwen while keeping Qwen as the final author of the trainable assistant message.

This is deliberately treated as `advisor_distilled_tau`, not as clean Qwen-only tau:

```text
clean_qwen_tau:
  state + screenshot -> Qwen reasoning_content + Qwen tool_calls

advisor_distilled_tau:
  full trajectory so far + current screenshot -> Qwen draft
  scheduled advisor turn:
    full trajectory so far + all observation screenshots + Qwen draft -> Opus free-form advice
    current state + Qwen draft + Opus advice -> Qwen final reasoning_content + Qwen final tool_calls
  non-advisor turn:
    Qwen draft is used directly as the final assistant message

opus_direct_tau:
  state + screenshot -> Opus reasoning/action
  not mixed into Qwen reasoning SFT
```

The core invariant is strict:

```text
tau_messages assistant row:
  reasoning_content must come from the same Qwen final call as tool_calls
```

Never combine a Qwen draft reasoning trace with an Opus/controller-selected action. That creates a silent reasoning/action mismatch: the text says one decision process, while the executed tool call came from another.

Opus may actively critique, suggest subgoals, point out likely cell/format/range mistakes, and propose alternative actions. The Opus prompt is intentionally plain: review the spreadsheet trajectory and Qwen's proposed next action, then provide concise advice. It does not mention HPT, hidden advisors, trainable data, or tau internals.

Advisor calls are deliberately scheduled, not run every turn. Each Opus request includes reasoning, tool calls, accumulated observations, and screenshots, so per-turn advice is too expensive and can turn the advisor into a step-by-step controller. The default policy is:

```text
advisor_first_turn = 3
advisor_interval = 5

advisor called on turns:
  3, 8, 13, 18, 23, 28, 33, ...
```

Turns before the first advisor call are clean Qwen-only turns. Non-advisor turns append the Qwen draft directly to `tau_messages` and execute it. Advisor turns create an audit trace containing Qwen draft, Opus advice, and Qwen final; only Qwen final is appended to trainable `tau_messages`.

The Qwen final prompt must not expose the advisor as a reviewer/controller. The current prompt passes Opus text as `Private correction notes` and instructs Qwen to use the notes silently, without mentioning notes, retry context, or external feedback in the final reasoning. This is intentionally a prompt-level mitigation first; if leakage persists in live data, add a fail-closed or retry check for trainable assistant text.

Advisor output budget should be generous. The default `advisor_max_tokens` is 8192, and `stop_reason=max_tokens` is fail-closed. Truncated advice should not be used to produce a Qwen final trajectory.

Opus receives the full trajectory context available to the collector:

```text
advisor input:
  task instruction
  all tau_messages so far:
    system/user/tool observations
    previous Qwen final reasoning_content
    previous Qwen final tool_calls
  executed action payloads so far
  all observation texts so far
  all observation screenshots so far as image blocks
  current Qwen draft reasoning_content/tool_calls
```

Opus output is stored only in an advisor/audit trace:

```text
task output directory:
  observation screenshots
  status.json with reward/termination result

advisor_trace.jsonl:
  Qwen draft reasoning/action
  Opus free-form advice
  Qwen final reasoning/action
```

The trainable `tau_messages` contain only the final Qwen assistant message and the WebGym observations. Opus feedback is not stored as a system/user/tool message in `tau_messages`, and it is not copied into `assistant.reasoning_content`.

Clean replay is still useful, but only as a verification and reconstruction tool. It can prove that the final action script deterministically reaches the same successful state and can regenerate observation screenshots. It cannot by itself produce reasoning supervision. If clean replay is used, the replayed `tau_messages` must either keep the original Qwen final reasoning/action pairs aligned by turn or be marked as action-only and excluded from reasoning SFT.

Anthropic Opus is not a direct Qwen-style reasoning teacher under the normal API contract. Claude 4/Opus can use internal thinking, but the readable output is summarized or omitted, while full thinking is preserved only through opaque `signature`/`redacted_thinking` blocks for API continuity. Therefore Opus traces are acceptable for advisor/audit/search, but not as full readable `reasoning_content` targets.

Implementation status:

```text
Qwen-only collection:
  WebOSWorld/tau/runtime.py
    shared WebOSGym tau runtime helpers
  WebOSWorld/tau/teacher_client.py
    OpenAI-compatible teacher client and provider-specific thinking extra_body
  WebOSWorld/tau/tau_collect.py
    single-task Qwen-authored WebOSGym tau collector
  WebOSWorld/tau/bulk_collect.py
    bulk Qwen-authored collection with resume/strict-accepted skip/failure isolation

Advisor-distilled collection:
  WebOSWorld/tau/advisor_client.py
    Anthropic/Opus native advisor client that returns free-form text advice
  WebOSWorld/tau/advisor_collect.py
    scheduled full-trajectory advisor input + Qwen draft -> Opus advice -> Qwen final author collector
  WebOSWorld/tau/advisor_bulk_collect.py
    separate bulk entry point that reuses resume/failure isolation utilities and advisor cadence knobs
```

Code organization status as of 2026-06-17:

```text
WebOSWorld/tau/runtime.py owns:
  observation image recording and API data-url generation
  tau_messages tool-observation message construction
  provider API observation content construction
  assistant/tool/user API-history updates
  teacher tool_call -> WebOSGym action conversion
  1000x1000 teacher coordinate -> screen-pixel coordinate scaling
  key normalization for Playwright/WebOSGym actions

WebOSWorld/tau/tau_collect.py owns:
  Qwen-only trajectory lifecycle
  WebOSGym start/action/reward loop
  Qwen assistant reasoning_content/tool_calls capture
  accepted trajectory packaging as WebGymTauTrajectory

WebOSWorld/tau/advisor_collect.py owns:
  advisor call cadence policy
  Qwen-only turns and scheduled full-trajectory Opus advice turns
  advisor trace capture outside trainable tau_messages
  final Qwen-authored trajectory packaging

WebOSWorld/tau/teacher_client.py owns:
  DashScope/SGLang OpenAI-compatible request construction
  provider-specific thinking preservation contract
  response normalization into assistant dicts

WebOSWorld/tau/advisor_client.py owns:
  Anthropic/Opus advisor request construction
  trajectory transcript/image payload construction
  free-form advisor text extraction
  fail-closed handling for stop_reason=max_tokens truncated advice
```

The cleanup intentionally keeps Qwen-only collection and advisor-distilled collection separate. The shared runtime layer contains only WebOSGym tau mechanics that are identical across both paths; it does not choose providers, judge acceptance, route tasks, or mutate trainable tau semantics.

Regression coverage after the cleanup:

```text
tests/WebOSWorld/test_tau_runtime_on_cpu.py
  storage image ref and API data-url separation
  no-output-dir data-url fallback
  assistant API-history append without leaking reasoning_content
  tool-result and updated screenshot observation append

existing tau tests retained:
  Qwen teacher client provider behavior
  Qwen collector WebOSGym path
  Qwen bulk resume/strict-accepted skip behavior
  advisor client full-trajectory request/free-form parsing and truncated-response fail-closed behavior
  advisor collector trainable/advisor trace separation and scheduled call cadence
  advisor bulk resume/failure isolation behavior

fresh verification command:
  /home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
    tests/WebOSWorld/test_tau_runtime_on_cpu.py \
    tests/WebOSWorld/test_tau_advisor_client_on_cpu.py \
    tests/WebOSWorld/test_tau_advisor_collect_on_cpu.py \
    tests/WebOSWorld/test_tau_advisor_bulk_collect_on_cpu.py \
    tests/WebOSWorld/test_tau_collect_on_cpu.py \
    tests/WebOSWorld/test_tau_teacher_client_on_cpu.py \
    tests/WebOSWorld/test_tau_bulk_collect_on_cpu.py -q

verified result:
  34 passed, 3 warnings
```

The advisor path is intentionally not added as another provider in `TauTeacherClient`. The Qwen-only path remains the baseline source for clean tau*, while the advisor path writes Opus content only to `advisor_trace.jsonl` and writes Qwen-authored final assistant messages to `tau_messages`.

Scheduled advisor probe on 2026-06-17:

```text
output root:
  /NHNHOME/OSWorld/data/webgym_tau_assets/advisor_distilled_scheduled_probe_3_20260617_205507

settings:
  qwen-provider=dashscope
  qwen-base-url=https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
  qwen-model=qwen3.7-plus
  max_turns=8
  parallelism=1
  advisor_first_turn=3
  advisor_interval=5
  teacher_guidance_id=spreadsheet_retry_precision_v2

result:
  total=3
  succeeded=3
  failed=0
  strict accepted=0
  all tasks produced advisor_trace.jsonl without the previous structured-schema validation failure
  every advisor trace used exactly turns [3, 8]
```

Qualitative observations:

```text
spreadsheet_annual_change_rate_1_2:
  Advisor turn 3 correctly diagnosed literal "\t" typed into the sheet and
  redirected Qwen to one-cell-at-a-time formulas.
  Final screenshot shows row-3 values 8000, -7500, 4000 in the target cells.
  Reward stayed 0 because max_turns=8 ended immediately after the last formula
  entry, before Qwen had a chance to verify and call DONE.

spreadsheet_bgcolor_column_1_2:
  Advisor correctly detected the core semantic error: the task requires
  background/fill color, while Qwen was drifting toward font color.
  Qwen still failed to complete within 8 turns and remained around selection /
  color-picker control. This is a model/control issue, not a scheduler error.

spreadsheet_calculate_profit_margin_2_4:
  Advisor turn 3 prevented a premature DONE and correctly identified that the
  formula output had shifted down one row (E3:E12 instead of E2:E11).
  Advisor turn 8 correctly advised abandoning the stuck Name Box loop, but the
  advice text appeared truncated in the trace. Before large advisor-distilled
  runs, increase advisor_max_tokens. The code now fails closed on Anthropic
  stop_reason=max_tokens so truncated advice is not silently used.
```

Private-notes prompt probe on 2026-06-17:

```text
output root:
  /NHNHOME/OSWorld/data/webgym_tau_assets/advisor_distilled_private_notes_probe_3_20260617_211631

settings:
  same 3 RL-parquet tasks as the scheduled probe
  parallelism=3
  max_turns=8
  advisor_first_turn=3
  advisor_interval=5
  advisor_max_tokens=8192
  advisor_timeout=600
  Qwen final prompt uses "Private correction notes" instead of "Reviewer advice"

result:
  total=3
  succeeded=3
  failed=0
  every advisor trace used exactly turns [3, 8]
  assistant content/reasoning scan found no reviewer/advisor/advice/Opus/Claude/private-notes leakage
  no stop_reason=max_tokens truncation failure occurred
```

Qualitative observations:

```text
spreadsheet_annual_change_rate_1_2:
  Qwen reached DONE by turn 8 and the final screenshot visibly contains the
  correct row-3 values 8000, -7500, and 4000. Reward was still 0, so this task
  needs separate verifier/session/save-state inspection rather than treating it
  as a pure reasoning failure.

spreadsheet_bgcolor_column_1_2:
  Advisor still correctly steers toward background/fill color, and Qwen no
  longer mentions reviewer/advisor wording. The run remained incomplete: Qwen
  spent too many turns around Name Box / selection control and did not apply
  the red fill within 8 turns.

spreadsheet_calculate_profit_margin_2_4:
  Advisor text was not truncated with 8192 tokens. The run was incomplete under
  the 8-turn smoke budget, reaching only the first few formulas. This remains a
  budget/control-efficiency case, not an advisor-leakage case.
```

Real-budget private-notes probe on 2026-06-17:

```text
output root:
  /NHNHOME/OSWorld/data/webgym_tau_assets/advisor_distilled_private_notes_realbudget_probe_3_20260617_212301

settings:
  same 3 RL-parquet tasks as the prior probes
  parallelism=3
  max_turns=36
  advisor_first_turn=3
  advisor_interval=5
  advisor_max_tokens=8192
  advisor_timeout=600

result:
  total=3
  succeeded=3
  failed=0
  strict accepted=0
  all tasks terminated with model_done
  assistant content/reasoning scan found no reviewer/advisor/advice/Opus/Claude/private-notes leakage
  no stop_reason=max_tokens truncation failure occurred
```

Qualitative observations:

```text
spreadsheet_annual_change_rate_1_2:
  Final screenshot visibly contains 8000, -7500, and 4000 in G3:I3, but reward
  is 0. The evaluator expects ratio changes, not absolute differences:
    G3 = "0.1"
    H3 = "-0.05"
    I3 = "0.1"
  Therefore this is a teacher task-understanding failure, not a WebGym/verifier
  failure.

spreadsheet_bgcolor_column_1_2:
  Qwen selected A1:A4 but applied red font color, not red background/fill color.
  The evaluator expects style.bg.rgb == "rgb(255, 0, 0)" for A1:A4. Reward 0 is
  correct. The advisor had warned about fill/background semantics, but Qwen
  still followed the font-color path.

spreadsheet_calculate_profit_margin_2_4:
  Final screenshot shows decimal ratios in E2:E11, but the evaluator for this
  specific task checks only:
    E2 = "0.267440325"
    E3 = "0.6035520833"
  Qwen entered longer precision values and also filled additional cells. Reward
  0 is consistent with exact-match evaluation. This task shows that the natural
  language instruction can be broader than the exact evaluator contract.
```

Operational lesson:

```text
For reward-0 advisor-distilled outputs, do not infer failure type from the
screenshot alone. Inspect the task evaluation rules:
  - annual-change tasks may expect ratios rather than absolute differences;
  - formatting tasks distinguish font color from background/fill color;
  - exact-match numeric tasks may require specific string precision and limited
    target ranges.

Before another rescue batch, consider giving Qwen the evaluator-derived target
cell/range hints only if this is allowed for teacher collection. If not allowed,
at minimum use evaluator inspection for post-run triage and retry prompting.
```

Current advisor-distilled decision:

```text
Use advisor-distilled tau only as a residual rescue path.

Default operational settings:
  qwen_model = qwen3.7-plus
  qwen_base_url = DashScope token-plan OpenAI-compatible endpoint
  advisor_model = Claude/Opus
  advisor_first_turn = 3
  advisor_interval = 5
  advisor_max_tokens = 8192
  advisor_timeout = 600
  max_turns = 36 for real collection
  parallelism = start at 3-6, then raise only after provider/WebGym stability is observed

Do not lower advisor_max_tokens for cost reasons. If the advisor response is
truncated, fail closed and retry with a larger budget rather than using partial
advice.
```

Advisor-distilled acceptance should be stricter than "process succeeded":

```text
strict accepted advisor-distilled tau:
  status == succeeded
  reward == 1.0
  terminated == true
  termination_reason == model_done
  tau_messages passes HptSftPayload validation
  every assistant reasoning_content and tool_calls pair comes from one Qwen final call
  advisor_trace exists for scheduled advisor turns
  no assistant text leaks advisor metadata
  no advisor response was truncated

advisor metadata leakage scan:
  scan only assistant content/reasoning_content, not image paths or prompt_uid
  reject or retry if these appear in trainable assistant text:
    reviewer
    advisor
    advice
    Opus
    Claude
    private correction notes
    external feedback
    retry context
```

The private-notes probe supports prompt-only leakage mitigation for now. It does
not prove the path is ready for bulk acceptance without post-run scanning. The
right next step is to run a small real-budget advisor batch with `max_turns=36`,
then compute strict accepted count, leakage count, truncation count, and a
manual quality sample before adding any advisor-distilled tau to the unified HPT
parquet.

## Local SGLang Runbook (On Hold)

This path is retained for reproducibility, but it is not the current tau* collection default. The local SGLang attempt reduced API cost but introduced enough operational risk that the default collection path moved back to DashScope token-plan `qwen3.7-plus`.

Observed blocker on 2026-06-15:

```text
server:
  nvidia/Qwen3.5-397B-A17B-NVFP4
  TP=4, DP=2
  mem_fraction_static=0.85

failure:
  Qwen multimodal image preprocessing on GPU0 repeatedly raised CUDA OOM
  failed allocation was only 192-240 MiB, but GPU0 free memory was ~137 MiB

reason:
  model/static/KV allocation left too little headroom for screenshot preprocessing
  reducing mem_fraction_static and parallelism could help, but this became an ops/debug task rather than tau* collection

decision:
  stop local SGLang tau* collection for now
  use DashScope token-plan qwen3.7-plus instead
```

Historical SGLang launch shape from the local experiment:

```bash
cd /NHNHOME/OSWorld
mkdir -p logs/nohup \
  .cache/sglang_qwen35_397b_nvfp4/torchinductor \
  .cache/sglang_qwen35_397b_nvfp4/triton \
  .cache/sglang_qwen35_397b_nvfp4/torch_extensions

export SGLANG_NUMA_BIND_V2=0
export SGLANG_ENABLE_TORCH_INFERENCE_MODE=1

export TORCHINDUCTOR_CACHE_DIR=/NHNHOME/OSWorld/.cache/sglang_qwen35_397b_nvfp4/torchinductor
export TRITON_CACHE_DIR=/NHNHOME/OSWorld/.cache/sglang_qwen35_397b_nvfp4/triton
export TORCH_EXTENSIONS_DIR=/NHNHOME/OSWorld/.cache/sglang_qwen35_397b_nvfp4/torch_extensions

nohup sglang serve \
  --model-path /NHNHOME/OSWorld/checkpoints/Qwen3.5-397B-A17B-NVFP4 \
  --served-model-name nvidia/Qwen3.5-397B-A17B-NVFP4 \
  --tensor-parallel-size 4 \
  --data-parallel-size 2 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --attention-backend trtllm_mha \
  --tokenizer-worker-num 6 \
  --quantization modelopt_fp4 \
  --fp4-gemm-backend flashinfer_cutlass \
  --kv-cache-dtype fp8_e4m3 \
  --moe-runner-backend flashinfer_trtllm \
  --chunked-prefill-size 32768 \
  --max-prefill-tokens 32768 \
  --max-running-requests 128 \
  --stream-interval 30 \
  --mem-fraction-static 0.85 \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 30000 \
  > logs/nohup/sglang_qwen35_397b_nvfp4.log 2>&1 &

echo $! > logs/nohup/sglang_qwen35_397b_nvfp4.pid
tail -f logs/nohup/sglang_qwen35_397b_nvfp4.log
```

The cache exports are required on this machine because `/tmp` is mounted with `noexec`. Without them, TorchInductor/Triton can compile a launcher `.so` under `/tmp`, then fail to import it with `failed to map segment from shared object`. Moving `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, and `TORCH_EXTENSIONS_DIR` under `/NHNHOME/OSWorld/.cache/...` keeps the generated shared objects on an executable filesystem.

Observed startup behavior on 2026-06-14:

```text
FlashInfer autotune can take several minutes on the first local Qwen3.5-397B
NVFP4 startup. This is not a failure by itself.

The healthy sequence is:
  Running FlashInfer autotune with cache: ...
  [AutoTuner]: Tuning flashinfer::trtllm_fp4_block_scale_moe: 100%
  FlashInfer autotune completed.
  Capture cuda graph begin.
  Capture cuda graph end.
  Application startup complete.
  Uvicorn running on http://0.0.0.0:30000
  The server is fired up and ready to roll!
```

Before starting tau* collection, verify both scheduler completeness and a real chat response:

```text
required scheduler processes:
  sglang::scheduler_DP0_TP0
  sglang::scheduler_DP0_TP1
  sglang::scheduler_DP1_TP0
  sglang::scheduler_DP1_TP1
  sglang::scheduler_DP2_TP0
  sglang::scheduler_DP2_TP1
  sglang::scheduler_DP3_TP0
  sglang::scheduler_DP3_TP1

minimum readiness:
  GET /v1/models returns nvidia/Qwen3.5-397B-A17B-NVFP4
  POST /v1/chat/completions returns 200 OK
  message.reasoning_content is non-empty under chat_template_kwargs.enable_thinking=True
```

If `/v1/models` works but DP0/TP workers are missing or defunct, the server is not healthy enough for tau* collection. Stop SGLang and relaunch from a clean state.

The `cutlass.cute.experimental` package-walk warning is not fatal in the observed run. It is caused by the CuTe experimental module requiring CUDA toolkit 13.1+, but SGLang continued through FlashInfer autotune, CUDA graph capture, and OpenAI-compatible serving. Do not add `--disable-flashinfer-autotune` by default. Use it only as a targeted diagnostic if startup repeatedly stops at `Running FlashInfer autotune...` and never reaches `FlashInfer autotune completed`.

Basic curl readiness checks:

```bash
curl -sS http://127.0.0.1:30000/v1/models

curl -sS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/Qwen3.5-397B-A17B-NVFP4",
    "messages": [
      {"role": "user", "content": "Think briefly, then answer: what is 2 + 3?"}
    ],
    "max_tokens": 256,
    "temperature": 0.2,
    "chat_template_kwargs": {"enable_thinking": true}
  }'

curl -sS http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/Qwen3.5-397B-A17B-NVFP4",
    "messages": [
      {"role": "user", "content": "Use the add tool to add 7 and 5. Do not answer directly."}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "add",
          "description": "Add two integers.",
          "parameters": {
            "type": "object",
            "properties": {
              "a": {"type": "integer"},
              "b": {"type": "integer"}
            },
            "required": ["a", "b"]
          }
        }
      }
    ],
    "tool_choice": "auto",
    "max_tokens": 512,
    "temperature": 0.2,
    "chat_template_kwargs": {"enable_thinking": true}
  }'
```

Observed curl smoke results on 2026-06-14:

```text
GET /v1/models:
  served id = nvidia/Qwen3.5-397B-A17B-NVFP4
  max_model_len = 262144

simple chat:
  finish_reason = stop
  message.reasoning_content present = true
  usage.reasoning_tokens present
  content = "5" for a 2 + 3 sanity prompt

tool-call chat with tool_choice="auto":
  finish_reason = tool_calls
  message.reasoning_content present = true
  tool_calls[0].function.name = add
  tool_calls[0].function.arguments = {"a": 7, "b": 5}
```

Avoid using forced `tool_choice={"type":"function", ...}` as the main smoke proxy for WebOS tau* collection. In the observed local Qwen3.5/SGLang run it produced a structured tool call, but the argument values contained parser marker artifacts such as `</parameter|>`. The natural `tool_choice="auto"` path produced clean JSON arguments and is closer to the WebOS agent loop collection path.

Before WebOSGym collection, run a cheap OpenAI-compatible API smoke against the local server.

```bash
cd /NHNHOME/OSWorld

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python \
  -m WebOSWorld.tau.teacher_client \
  --provider sglang \
  --mode tool \
  --max-tokens 2048 \
  --temperature 0.2
```

Expected checks:

```text
assistant.reasoning_content is non-empty
assistant.tool_calls is structured
tool_calls[].function.arguments normalizes to a dict
no DashScope key is required
```

Then run a small WebOSGym trajectory collection. Use the task file that matches the running Surfgym server config.

```bash
cd /NHNHOME/OSWorld

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python \
  -m WebOSWorld.tau.tau_collect \
  --provider sglang \
  --task-file /NHNHOME/OSWorld/surfgym/packages/surfgym-task/src/surfgym_task/data/spreadsheet/out/augmented.jsonl \
  --limit 1 \
  --max-turns 36 \
  --max-tokens 8192 \
  --temperature 0.2 \
  --output-dir /NHNHOME/OSWorld/data/webgym_tau_assets/local_qwen35_nvfp4_smoke
```

For full RL-parquet tau* collection, use the bulk runner instead of passing a large `--limit` to the single-task smoke collector. The bulk runner reads task ids from the RL parquet, resolves them against the Surfgym task JSONL, writes one output directory per task, skips only strict accepted task outputs, records failures per task, and runs tasks in parallel.

The first full local collection should exclude the already accepted Qwen3.7-Max tau* tasks. The filtered RL parquet is:

```text
/NHNHOME/OSWorld/data/webgym_rl_missing_qwen37_max_accepted_20260614/train.parquet
/NHNHOME/OSWorld/data/webgym_rl_missing_qwen37_max_accepted_20260614/val.parquet

source rows: 647
excluded strict accepted Qwen3.7-Max task ids: 18
remaining rows to collect: 629
```

```bash
cd /NHNHOME/OSWorld
mkdir -p logs/nohup

nohup /home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python \
  -m WebOSWorld.tau.bulk_collect \
  --provider sglang \
  --rl-parquet /NHNHOME/OSWorld/data/webgym_rl_missing_qwen37_max_accepted_20260614/train.parquet \
  --task-file /NHNHOME/OSWorld/surfgym/packages/surfgym-task/src/surfgym_task/data/spreadsheet/out/augmented.jsonl \
  --output-dir /NHNHOME/OSWorld/data/webgym_tau_assets/local_qwen35_nvfp4_full_rl_20260614_233916 \
  --parallelism 32 \
  --max-turns 36 \
  --max-tokens 8192 \
  --temperature 0.6 \
  --top-p 0.95 \
  --teacher-timeout 3600 \
  > logs/nohup/tau_bulk_qwen35_nvfp4_timeout3600.log 2>&1 &

echo $! > logs/nohup/tau_bulk_qwen35_nvfp4.pid
tail -f logs/nohup/tau_bulk_qwen35_nvfp4_timeout3600.log
```

For `--parallelism 32`, Surfgym must be running with the enlarged spreadsheet pool, not the older 96x4 pool.

```text
required active Surfgym capacity:
  task_file_path = packages/surfgym-task/src/surfgym_task/data/spreadsheet/out/augmented.jsonl
  wavepool.instances = 192
  wavepool.contexts_per_instance = 8
  total contexts = 1536
  gateway_workers = 128
  gateway_in_flight = 128

runtime check:
  wavepool.instance.server count = 192
  --contexts-per-instance 8
  ports = 9000-9191
```

Bulk output contract:

```text
<output_dir>/<task_id>/tau_trajectories.jsonl   # one materialized trajectory if succeeded
<output_dir>/<task_id>/review.md                # human review artifact
<output_dir>/<task_id>/status.json              # succeeded / skipped / failed
<output_dir>/<task_id>/error.txt                # traceback for failed tasks only
<output_dir>/bulk_manifest.jsonl                # task completion events
<output_dir>/bulk_summary.json                  # final aggregate counts
```

The skip check is intentionally strict. A task output is skipped only when the existing `tau_trajectories.jsonl` is a valid accepted tau*:

```text
reward == 1.0
terminated == True
termination_reason == "model_done"
task_id matches the directory task
tau_messages validates as HptSftPayload
```

Broken, mismatched, partial, reward-0, or non-terminated outputs are not skipped; they are retried on the next run. This prevents failed but well-formed trajectories from being silently treated as completed tau*.

For retrying previously failed spreadsheet tasks, add the collection-only guidance flag:

```bash
--teacher-guidance-id spreadsheet_retry_precision_v1
```

This guidance is appended only to the teacher API system prompt and must not appear in final `tau_messages`.

References:

- NVIDIA HF model card: https://huggingface.co/nvidia/Qwen3.5-397B-A17B-NVFP4
- NVIDIA NIM model card: https://build.nvidia.com/qwen/qwen3.5-397b-a17b/modelcard
- SGLang Qwen models guide: https://sgl-project-sglang-93.mintlify.app/models/qwen
- SGLang quantization docs: https://sgl-project.github.io/advanced_features/quantization.html
- SGLang Qwen3.5-397B support tracker: https://github.com/sgl-project/sglang/issues/20024
- Alibaba Cloud OpenAI-compatible Chat API: https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions

## Tau* Message Contract

`tau_messages`는 role-based transcript로 저장한다.

```python
[
    {"role": "system", "content": "...web tool agent instruction..."},
    {"role": "user", "content": "...original task instruction..."},
    {
        "role": "tool",
        "content": [
            {"type": "image", "image": "...initial screenshot ref..."},
            {"type": "text", "text": "...initial WebOSGym observation..."},
        ],
    },
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "...teacher reasoning...",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "CLICK",
                    "arguments": {"coordinate": [531, 582]},
                },
            }
        ],
    },
    {
        "role": "tool",
        "content": [
            {"type": "image", "image": "...next screenshot ref..."},
            {"type": "text", "text": "...actual WebOSGym result..."},
        ],
    },
]
```

Contract:

- Every message must have `content`. Assistant tool-call turns may use `content=""`.
- `reasoning_content` is preserved for SFT unless the local chat template forces a compatibility serialization.
- `tool_calls.function.arguments` must be normalized to parsed dict/list, not raw JSON string.
- Initial observation and action results are `tool` role context, not new `user` instructions.
- System/user/tool-result/screenshot tokens are context. Assistant reasoning/action/tool-call/content tokens are supervised target.
- Every accepted sample must pass `HptSftPayload -> HptTauToAgentLoopOutputAdapter -> AgentLoopOutput/DataProto` materialization before it enters final HPT parquet.

## Collection Flow

Trajectory collection does not use the full fully async RL launcher as a teacher rollout collector. Trainer, actor update, async queue, and PPO/GRPO batch assembly add cost and failure surface unrelated to tau collection.

Instead, reuse the existing RL/WebOSGym contract and replace only model generation with an OpenAI-compatible teacher call.

```text
reuse:
  RL/HPT parquet row selection
  prompt/task_id/tools_kwargs contract
  WebOSGym session lifecycle
  WebOSGym action execution
  screenshot/tool observation handling
  reward fetch and trajectory trace logging

replace:
  training rollout model generation

with:
  teacher OpenAI-compatible chat completion
```

Collector maintains two views:

```text
execution/API view:
  provider-compatible messages
  image_url payload
  no historical reasoning_content in API input
  actions normalized for WebOSGym execution

training/storage view:
  HPT-compatible tau_messages
  tool role observations
  reasoning_content preserved
  structured tool_calls preserved
```

Required pipeline:

1. Provider smoke: text chat, reasoning capture, tool-call shape, multimodal screenshot input.
2. Source row selection: deterministic spreadsheet tasks whose `task_id` exists in the active Surfgym task file.
3. Environment rollout: source row -> WebOSGym session -> teacher action -> WebOSGym execution -> next observation -> repeat.
4. Human/automatic curation: keep only environment-derived useful trajectories.
5. Materialization preflight: validate every non-null `tau_messages` through the real HPT adapter path.
6. Build unified HPT parquet: source RL row + `prompt_uid` + optional `tau_messages`.
7. HPT smoke: force SFT route first, then mixed route.

## Sampling And Acceptance

Tau collection is not a speed benchmark. Use enough budget to preserve reasoning/action coupling, but reject repeated no-progress trajectories.

```text
provider/tool smoke:
  max_turns = 5-8
  max_tokens = 1024-2048

curated collection:
  max_turns = 24
  max_tokens = 4096-8192
  temperature = 0.6
  top_p = 0.95

failed-candidate retry:
  max_turns = 36
  max_tokens = 8192
  temperature = 0.6
  top_p = 0.95
  teacher_timeout = 3600
  teacher_guidance_id = spreadsheet_retry_precision_v1
```

Strict acceptance:

```text
reward == 1.0
terminated == True
termination_reason == "model_done"
valid assistant/tool/result ordering
actions actually executed in WebOSGym
no malformed tool-call text
no secret/private content
passes HPT materialization validation
```

Reward alone is not enough. Spreadsheet tasks can fail because of value type, displayed precision, fill-vs-font styling, unit text, partial completion, or final `DONE` timing. Screenshot/manual spot checks remain part of curation.

Failed candidate retry may use collection-only teacher guidance. The current guidance id is `spreadsheet_retry_precision_v1`; its source of truth is `TEACHER_GUIDANCE_BY_ID` in `WebOSWorld/tau/tau_collect.py`. Guidance is appended only to the teacher API system prompt, never stored in final `tau_messages`.

Sampling uses Surfgym spreadsheet `complexity` as a rough proxy. It is not equal to UI action count, but it is useful for coverage.

```text
available high-complexity distribution:
  complexity >= 6: 105 tasks
  6: 37, 7: 26, 8: 17, 9: 11, 10: 7, 11: 4, 12: 2, 13: 1

curated target:
  complexity 6: 8-10 accepted tau*
  complexity 7-8: 6 accepted tau*
  complexity 9-10: 3-4 accepted tau*
  complexity 11-13: 1-2 accepted tau*
  complexity 1-3 anchors: 4-6 accepted tau*
```

Task selection should balance complexity and family coverage. High-complexity candidates are concentrated around `calculate_revenue`, `calculate_profit`, `recognize_pass_fail`, `calculate_total`, `manager_lookup`, and `table_create`.

## Current State

Current provider decision on 2026-06-15:

```text
default collection provider:
  DashScope token-plan endpoint
  base_url = https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
  model = qwen3.7-plus

reason:
  qwen3.7-plus is a Qwen-family multimodal agent model
  OpenAI-compatible API works with the existing tau collector
  reasoning_content is preserved through enable_thinking/preserve_thinking
  screenshot input and tool_calls were smoke-tested successfully

not current default:
  local SGLang nvidia/Qwen3.5-397B-A17B-NVFP4
  local run produced useful accepted tau*, but multimodal GPU OOM and server ops cost were too high
```

Verified qwen3.7-plus smoke on 2026-06-15:

```text
endpoint:
  https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1

model:
  qwen3.7-plus

text sanity:
  finish_reason = stop
  content = "OK"
  reasoning_content present = true

multimodal screenshot:
  input = existing WebOS spreadsheet screenshot
  model correctly identified spreadsheet content
  prompt_tokens included image_tokens
  reasoning_content present = true

multimodal + tool call:
  finish_reason = tool_calls
  tool_call = report_observation
  arguments normalized as valid JSON
  reasoning_content present = true
```

Active failed-task retry run as of 2026-06-15 20:44:

```text
process:
  PID = 3059894
  status = running
  elapsed ~= 20 minutes

input:
  /NHNHOME/OSWorld/data/webgym_rl_failed_local_qwen35_nvfp4_20260615/train.parquet
  rows = 344
  source = tasks that failed in the local SGLang output directory

output:
  /NHNHOME/OSWorld/data/webgym_tau_assets/dashscope_qwen37_plus_failed_local_qwen35_20260615_202452

args:
  provider = dashscope
  base_url = https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
  model = qwen3.7-plus
  parallelism = 32
  max_turns = 36
  max_tokens = 8192
  temperature = 0.6
  top_p = 0.95
  teacher_timeout = 3600

intermediate result:
  status files = 198 / 344
  succeeded = 98
  failed = 100
  reward=1.0 = 22
  reward=0.0 = 76
  failed RateLimitError = 99
  failed ValidationError = 1

interpretation:
  pipeline is working, but parallelism=32 is too high for this endpoint
  keep this run only as an opportunistic pass
  next retry should target non-accepted/failed tasks with parallelism=8 or 12
```

Provider transition record from 2026-06-14/early 2026-06-15:

```text
old:
  DashScope Qwen3.7-Max collection worked but became too expensive and hit quota.

experimental:
  local SGLang server
  nvidia/Qwen3.5-397B-A17B-NVFP4
  OpenAI-compatible endpoint, e.g. http://127.0.0.1:30000/v1

implemented provider split:
  --provider dashscope:
    DashScope env key or --api-key
    root extra_body enable_thinking/preserve_thinking
  --provider sglang:
    api_key="EMPTY" by default
    chat_template_kwargs.enable_thinking=True

first required validation:
  text chat smoke
  reasoning capture smoke
  tool-call smoke
  multimodal screenshot smoke
  one WebOSGym trajectory smoke
  accepted tau* materialization preflight
```

Current retained HPT smoke dataset:

```text
/NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet
/NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/val.parquet

train rows:
  18 rows with strict accepted tau_messages
  32 rows with tau_messages=None from complexity 1-2 fallback tasks
```

Expanded mixed HPT smoke result:

```text
log:
  /NHNHOME/OSWorld/logs/nohup/smoke_hpt.log

rollout dump:
  /NHNHOME/OSWorld/logs/rollout_data/smoke_qwen35_webgym_fully_async_hpt_tool_veomni_20260614_051106

wandb:
  https://wandb.ai/eoeldroal-sogang-university/HPT_smoke/runs/963aw0o2

route summary:
  count/total_generated_samples = 50
  hpt/num_sft_routed = 18
  hpt/num_rl_routed = 32
  hpt/missing_tau_count = 32
```

This validated the data-level contract: rows with `tau_messages` routed/materialized as SFT under forced SFT routing, and rows with `tau_messages=None` produced visible missing-tau fallback behavior. The run logged `actor/hpt/sft_loss_component`, `actor/hpt/rl_loss_component`, `actor/hpt/sft_response_token_count`, and `actor/hpt/sft_nll`.

Current tau collection artifacts:

```text
curated v0:
  /NHNHOME/OSWorld/data/webgym_tau_assets/qwen37_curated_v0_20260614
  attempted = 25
  strict accepted = 14

retry precision v1:
  /NHNHOME/OSWorld/data/webgym_tau_assets/qwen37_retry_precision_v1_20260614
  target = 11 failed/suspicious tasks
  completed jsonl = 9
  strict accepted = 4
  API quota failures = 2

current strict accepted total:
  18

filtered local collection source:
  /NHNHOME/OSWorld/data/webgym_rl_missing_qwen37_max_accepted_20260614/train.parquet
  rows = 629
  accepted-overlap check = 0
```

Local bulk run status on 2026-06-15:

```text
output:
  /NHNHOME/OSWorld/data/webgym_tau_assets/local_qwen35_nvfp4_full_rl_20260614_233916

provider:
  local SGLang
  nvidia/Qwen3.5-397B-A17B-NVFP4
  TP=2, DP=4

collection args:
  parallelism = 32
  max_turns = 36
  max_tokens = 8192
  temperature = 0.6
  top_p = 0.95
  teacher_timeout = 3600
  teacher_guidance_id = none

runtime checks:
  SGLang scheduler processes = 8/8
  SGLang /v1/models = ok
  chat completion smoke = ok with reasoning_content
  Surfgym health = ok
  active Surfgym pool = 192 instances * 8 contexts = 1536 contexts

unguided pass result:
  bulk_manifest rows = 1203
  unique RL tasks = 629
  strict accepted = 243
  non-accepted = 386
  wall time ~= 1h29m
```

The unguided local pass finished and produced useful accepted tau*, but it did not solve the hard tail. Default bulk retry now skips strict-accepted outputs and regenerates only non-accepted tasks unless `--force-regenerate-all` is set.

Guided non-accepted retry incident on 2026-06-15:

```text
command intent:
  regenerate only the 386 non-accepted tasks
  teacher_guidance_id = spreadsheet_retry_precision_v1
  parallelism = 32
  max_turns = 36
  max_tokens = 8192
  temperature = 0.6
  top_p = 0.95
  teacher_timeout = 3600

observed before stall:
  guided rows appended = 93
  succeeded = 90
  failed = 3
  strict accepted gain = 3
  manifest stopped updating at 2026-06-15 14:44:40

runtime symptom:
  tau collector process still alive
  32 ESTABLISHED client sockets to SGLang remained open
  23 CLOSE-WAIT sockets accumulated
  SGLang /v1/models still returned 200
  actual completion traffic stopped
  only DP0 TP0/TP1 kept GPU SM at ~99%; DP1-3 held memory but did not use SM
```

Root cause evidence from the SGLang log:

```text
13:51:07:
  ProcessGroupNCCL watchdog caught ALLREDUCE timeout.
  WorkNCCL SeqNum=558818, OpType=ALLREDUCE, NumelIn=48578560.
  Timeout was 600000ms, so the failed collective likely began around 13:41:07.

stack:
  sglang/srt/distributed/parallel_state.py all_reduce
  sglang/srt/models/qwen2_moe.py forward
  sglang/srt/models/qwen3_5.py forward
  sglang/srt/managers/mm_utils.py general_mm_embed_routine
  sglang/srt/models/qwen3_vl.py forward
  scheduler run_batch / event_loop_normal

13:52:07:
  PyTorch warned that subsequent GPU operations might run on corrupted/incomplete data.

13:59:07 and 14:09:34:
  NCCL watchdog attempted to terminate after collective timeout/watchdog hang.
```

Important interpretation:

```text
/v1/models health is not sufficient after NCCL failure.
If SGLang logs any NCCL timeout/watchdog failure, treat the server as corrupted.
Stop the tau collector, stop SGLang, and relaunch from a clean state before continuing.
Outputs generated after the failed collective start time should be marked suspect.
```

For this incident, the conservative suspect window starts at roughly `2026-06-15 13:41:07`. Ten task status files were written after that point; one of them was strict accepted:

```text
suspect strict accepted:
  spreadsheet_calculate_revenue_and_summarize_3_9
```

Do not count this one as trusted accepted tau* until it is inspected or regenerated on a clean SGLang server.

The three late `WebOsGymRemoteError` failures are interpreted as downstream
symptoms, not primary Surfgym capacity failures:

```text
failed tasks:
  spreadsheet_calculate_profit_margin_1_8
  spreadsheet_calculate_revenue_and_summarize_9_12
  spreadsheet_calculate_profit_margin_3_8

observed:
  each failed in WebOsGymClient.reward(...)
  error = "Session ... is not active. Please request a start action first."
  task durations were 3885-4508 sec

interpretation:
  the task had already started a WebGym session, then waited too long on a
  teacher/SGLang path after the SGLang NCCL failure. By the time final reward
  was requested, Surfgym no longer had an active session for that id.
```

Current interpretation of the trigger:

```text
not yet proven:
  a single bad task id or a deterministic collector bug

strongly supported:
  local SGLang TP=2/DP=4 became internally unhealthy after a TP allreduce hang.
  The collector then held open HTTP connections and waited for completions that
  would not finish. This is why 32 client connections existed while only DP0
  TP0/TP1 showed GPU SM activity.

important nuance:
  collector parallelism=32 means up to 32 concurrent task threads, not 32
  continuous model decodes. Each task alternates between teacher calls and
  WebGym action/observe/reward calls, so instantaneous SGLang running requests
  can be much lower. Before the NCCL timeout, SGLang logs showed roughly
  1-5 running requests per DP, with long multimodal contexts sometimes reaching
  100k+ full tokens.

current SGLang server args:
  sglang==0.5.12
  torch==2.11.0+cu130
  TP=2, DP=4
  attention_backend=triton
  mamba_backend=triton
  linear_attn_backend=triton
  sampling_backend=flashinfer
  disable_custom_all_reduce=False
  enable_flashinfer_allreduce_fusion=True
```

Updated baseline profile after local SGLang/source investigation:

```text
  cookbook-aligned TP=4
  local throughput scale = native DP=2
  attention_backend=trtllm_mha
  mm_attention_backend=fa4
  fp4_gemm_backend=flashinfer_cutlass
  kv_cache_dtype=fp8_e4m3
  moe_runner_backend=flashinfer_trtllm
  chunked_prefill_size=32768
  max_prefill_tokens=32768
  max_running_requests=128
  stream_interval=30
  tokenizer_worker_num=6
  mem_fraction_static=0.85
```

Do not set `--enforce-disable-flashinfer-allreduce-fusion` or
`--disable-custom-all-reduce` in the baseline. They are diagnostic switches only
if the cookbook-aligned profile still reproduces NCCL allreduce failure.

Optional knobs that are intentionally not part of the baseline:

```text
startup-only:
  --model-loader-extra-config '{"enable_multithread_load":"true","num_threads":64}'
  --weight-loader-prefetch-checkpoints

multimodal-backend experiment:
  --mm-attention-backend fa4

debug-only:
  --watchdog-timeout 1800
  --enforce-disable-flashinfer-allreduce-fusion
  --disable-custom-all-reduce
```

Next diagnostic run should not merely check `/v1/models`. It should watch for
NCCL errors while collecting:

```bash
rg -n "NCCL|ProcessGroupNCCL|watchdog|DistBackendError|collective timeout" \
  logs/nohup/sglang_qwen35_397b_nvfp4.log
```

If the same NCCL failure recurs, reduce stress before changing data semantics:

```text
first stability knobs to test:
  use cookbook-aligned TP=4/DP=2 before changing collector semantics
  keep B200 NVFP4 backend/KV/prefill/request-cap flags aligned with SGLang docs
  lower collector --parallelism from 48 to 32/16 only if the server shows queue
  buildup or NCCL instability under this aligned profile
  if NCCL allreduce still fails, test allreduce fusion/custom allreduce switches
  one at a time as diagnostics
  lower per-request max_tokens only after confirming quality impact
```

Data quality is still the main concern: many completed trajectories are `reward=0.0`, so accepted tau* count should be computed by the strict acceptance rule, not by task completion count.

Known data-quality issue from smoke: at least one SFT row produced `response_length/max=66990`, above current smoke `data.max_response_length=51200`. Accepted tau* should pass processor-based response length and image-budget preflight before longer HPT runs.

## Guardrails

- Do not start large collection until local SGLang produces coherent reasoning, valid tool calls, valid multimodal screenshot handling, and materializable tau* on representative spreadsheet tasks.
- Do not silently accept no-reasoning local SGLang outputs. Mark or reject them.
- Do not store collection-only teacher guidance in `tau_messages`.
- Do not store Opus/Claude advisor feedback in `tau_messages`; keep it in advisor/audit traces only.
- Do not mix reasoning and action from different authors or calls. `assistant.reasoning_content` and `assistant.tool_calls` in a trainable row must be emitted by the same final Qwen call.
- Do not treat advisor-distilled tau as clean Qwen-only tau. Mark it explicitly so later HPT/SFT analysis can separate clean and advisor-assisted data.
- Do not invent or repair action/result semantics by hand. Formatting cleanup is allowed; environment-derived `state -> action -> next state` is the safety property.
- Do not assume a text-only provider smoke proves screenshot/tool-call tau collection.
- Do not treat reward-0 retry failures as pure budget failures. Inspect screenshot/action logs first.
- Do not scale HPT runs until overlong tau* response/image budgets are explicit.
- RL branch gradient smoke needs at least one prompt where `rollout.n=8` yields mixed success/failure; all-equal reward groups give zero GRPO advantage.

## Next Steps

```text
Current strict accepted task-id union:
  full RL tasks = 647
  strict accepted union = 457
  remaining = 190

The remaining tasks are the hard tail after clean Qwen, plus-guided, max-probe,
and advisor-distilled probe roots. Do not rely on older 441/206 notes when
building new residual shards.

40-task residual shard note, 2026-06-17:
  input parquet:
    data/webgym_rl_advisor_residual_40_20260617/train.parquet

  p4 foreground probe:
    output:
      data/webgym_tau_assets/advisor_distilled_private_notes_residual_40_foreground_20260617_221620
    observation:
      WebGym and advisor-distilled loop started correctly, but Anthropic advisor
      calls produced repeated 529 overloaded errors. Stop using p4 as the
      default for this advisor profile unless retry/backoff is added.

  p2 rerun:
    output:
      data/webgym_tau_assets/advisor_distilled_private_notes_residual_40_p2_20260617_222030
    result:
      invalid collection run. Surfgym gateway/wavepool went down mid-run, and
      all 40 tasks were recorded as ConnectError. Do not count this root as
      accepted or rejected model capability evidence.

  p2 retry after Surfgym recovery:
    output:
      data/webgym_tau_assets/advisor_distilled_private_notes_residual_40_p2_retry_20260617_222954
    result:
      completed 40 tasks: succeeded=39, failed=1. The single failed task was
      `spreadsheet_annual_change_rate_2_4`, fail-closed because the Anthropic
      advisor response was truncated at `advisor_max_tokens=8192`. Strict
      accepted=0. One task (`spreadsheet_bold_duplicate_item_1_2`) reached
      reward=1.0 but did not terminate with `model_done`, so it is not a
      trainable tau* under the current strict acceptance rule. Treat this run as
      stable execution evidence for p2, not as accepted tau* gain.

  operational rule:
    For advisor-distilled shard runs, check Surfgym health before and after the
    run. A root dominated by ConnectError is an environment failure, not a tau*
    quality signal.

Current rescue policy:
  1. Keep qwen3.7-plus as the final tau author whenever reasoning supervision
     is required. Direct Opus/Claude output is not a Qwen-style reasoning
     target under the normal API contract.

  2. For the remaining hard tail, prototype advisor-distilled collection:
     Qwen draft -> Opus advisor critique -> Qwen final reasoning/action.
     Store Opus content only in advisor_trace and store only Qwen final
     reasoning/action in tau_messages.

  3. Keep output roots separate by rescue purpose so analysis stays clear:
     clean-qwen, plus-guided, and advisor-distilled outputs should not be
     mixed unless the goal is only final coverage.

After rescue:
  compute strict accepted union again,
  inspect reward=1 but non-strict cases,
  run processor-based tau* length/image-budget preflight,
  build the next unified HPT parquet from strict accepted union,
  run HPT smoke with matched step/sample budget and at least one mixed-success RL group.
```
