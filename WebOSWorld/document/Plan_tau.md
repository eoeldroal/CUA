# Qwen3.7-Max Tau* Collection Plan

## Goal

HPT smoke run에 사용할 작은 `tau*` dataset을 만든다. 목적은 학습 성능 검증이 아니라, 기존 fully async WebOSWorld RL path 위에서 아래 경로가 실제 run 수준으로 동작하는지 확인하는 것이다.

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

## Source Dataset Contract

최종 HPT smoke dataset은 기존 RL row에 HPT용 필드를 덧붙인 unified parquet으로 둔다.

```text
source RL row:
  prompt
  agent_name
  reward_model
  extra_info.tools_kwargs.web_osgym.create_kwargs.task_id
  ...

HPT smoke row:
  all source RL fields unchanged
  prompt_uid
  tau_messages            # optional / nullable
```

`prompt_uid`는 prompt-level source id다. veRL runtime의 `uid`와 다르며, advantage grouping이나 balance에 쓰지 않는다.

```text
prompt_uid = "webgym:tau-smoke:{split}:{task_id}:{row_index}"
```

`tau_messages=None`인 row는 failure가 아니다. SFT route가 선택됐지만 해당 row에 `tau*`가 없을 때, warning/metric을 남기고 기존 RL rollout으로 fallback하는 경로를 검증하기 위한 row다.

초기 계획 smoke 규모:

```text
train rows: 4
val rows: 2
tau_messages coverage:
  2-4 train rows with curated tau_messages
  at least 1 row with tau_messages=None
```

현재 expanded smoke 규모:

```text
train rows: 50
tau_messages coverage:
  18 rows with strict accepted tau_messages
  32 rows with tau_messages=None from complexity 1-2 fallback tasks

val rows: small held-out split for loader/config sanity

dataset:
  /NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet
  /NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/val.parquet
```

중요한 전제는 RL parquet의 `task_id`와 현재 실행 중인 Surfgym task file이 반드시 맞아야 한다는 점이다. 임의 synthetic task를 만들면 parquet은 만들어져도 WebOSGym server가 task를 모르는 상태가 될 수 있다.

현재 확인된 RL parquet/task file 관계:

```text
source RL parquet:
  /NHNHOME/OSWorld/data/webgym_rl/train.parquet
  647 spreadsheet tasks

matching Surfgym task file:
  /NHNHOME/OSWorld/surfgym/packages/surfgym-task/src/surfgym_task/data/spreadsheet/out/augmented.jsonl
```

Collection이나 HPT smoke를 시작하기 전에 `surfgym/scripts/config.json`의 `task_file_path`를 기준으로 실제 서버가 사용할 task file을 resolve하고, HPT parquet의 모든 `extra_info.tools_kwargs.web_osgym.create_kwargs.task_id`가 그 task file 안에 있는지 preflight로 확인한다. `config.json`만 맞고 서버가 오래된 config로 떠 있는 경우도 있으므로, 가능하면 gateway/wavepool process command line이 같은 config path를 물고 있는지도 함께 확인한다.

## Teacher And API Contract

Teacher는 Qwen3.7-Max 계열을 사용한다. Student/train side가 Qwen3.5 계열이므로, GPT/Claude 같은 더 먼 계열의 frontier model보다 Qwen3.7-Max가 reasoning style, tool-call formatting, action granularity, failure recovery pattern 측면에서 더 가까운 teacher trajectory를 줄 가능성이 높다.

즉 Qwen3.7-Max를 쓰는 목적은 단순 oracle 품질이 아니라, Qwen student가 안정적으로 흡수할 수 있는 같은 계열의 high-quality production trajectory를 만드는 것이다.

API는 OpenAI-compatible Chat Completions 형식으로 호출한다. 인증은 OpenAI key가 아니라 DashScope/Alibaba Cloud Model Studio key를 사용한다.

```python
from openai import OpenAI

client = OpenAI(
    api_key=api_key,
    base_url="https://ws-u5nflb1ueww7lqaw.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
)
```

Local `.env` key lookup 우선순위:

```text
DASHSCOPE_API_KEY      # canonical
DASHSCAPE_API_KEY      # current local typo fallback
```

`OPENAI_API_KEY`는 reward judge 등 기존 OpenAI 용도와 섞일 수 있으므로 Qwen teacher collection에는 사용하지 않는다.

기본 model id:

```text
qwen3.7-max-2026-06-08
```

fallback 후보:

```text
qwen3.7-max
```

Qwen3.5~Qwen3.7 계열의 production WebOS task 사용 양상은 reasoning 후 action을 내는 형태다. 따라서 teacher 호출은 reasoning을 켜고, 최종 `tau_messages`에도 student가 학습할 reasoning text를 보존한다.

```python
response = client.chat.completions.create(
    model="qwen3.7-max-2026-06-08",
    messages=messages,
    tools=tools,
    temperature=0.2,
    extra_body={
        "enable_thinking": True,
        "preserve_thinking": True,
    },
)
```

Reasoning을 제거하는 option은 v1에서 허용하지 않는다. 비용은 reasoning 제거가 아니라 sample 수, task 난이도, `max_turns`, `max_tokens`로 제어한다.

References:

- Alibaba Cloud OpenAI-compatible Chat API: https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions
- Alibaba Cloud OpenAI-compatible BASE_URL: https://www.alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope
- Qwen3.7 release/model update notes: https://help.aliyun.com/zh/model-studio/newly-released-models

## Tau* Message Contract

`tau_messages`는 role-based transcript로 저장한다. 최소 role set은 현재 HPT payload validator와 맞춘다.

```text
system
user
assistant
tool
```

권장 형태:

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
        "reasoning_content": "...teacher reasoning about the screen and next action...",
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

계약:

- `HptSftPayload`는 모든 message에 `content` key가 있기를 요구한다. Structured tool-call assistant turn의 `content`는 빈 문자열이어도 된다.
- `reasoning_content`는 보존한다. Qwen3.5 template에서 렌더링되지 않는 구조가 발견되면, compatibility serialization으로 assistant `content`에 `<think>...</think>`를 materialize한다.
- `tool_calls.function.arguments`는 raw JSON string이 아니라 parsed dict/list로 normalize한다.
- Initial observation과 action result는 새로운 human instruction이 아니므로 `user`가 아니라 `tool` role로 둔다.
- `tool` role의 image/text는 context이며 loss target이 아니다. Assistant reasoning/action/tool-call/content만 SFT target이다.
- system/user/tool-result/screenshot은 context이고, assistant action/token만 supervised target이다.

Accepted candidate는 final parquet에 넣기 전에 반드시 materialization 검증을 통과해야 한다.

```text
tau_messages
  -> HptSftPayload
  -> HptTauToAgentLoopOutputAdapter
  -> AgentLoopOutput
  -> DataProto
  -> response_mask has assistant target tokens
```

## Collection Architecture

Trajectory collection은 full fully async RL launcher를 teacher rollout 수집기로 쓰지 않는다. Trainer, actor update, async queue, PPO/GRPO batch assembly까지 함께 띄우면 수집 목적에 비해 비용과 실패면이 커진다.

대신 기존 RL 코드의 WebOSGym/AgentLoop 경계를 수집 모드로 재사용한다.

```text
reuse:
  RL/HPT parquet row selection
  prompt/task_id/tools_kwargs contract
  WebOsGymToolAgentLoop session lifecycle
  WebOSGym tool schema selection
  WebOSGym action execution
  screenshot/tool observation handling
  reward fetch and trajectory trace logging

replace:
  SGLang server_manager.generate(prompt_ids, ...)

with:
  Qwen3.7-Max OpenAI-compatible chat completion
  messages + tools + image observation
  reasoning_content + content + tool_calls capture
```

좋은 절단면은 `WebOsGymToolAgentLoop._handle_generating_state()` 근처다. 기존 loop가 session start, tool execution, observation append, reward fetch를 이미 책임지고 있으므로, collector는 teacher API response를 transcript에 append하고 structured `tool_calls`를 기존 WebOSGym execution path가 이해하는 형태로 넘기는 데 집중한다.

재사용 대상은 가능한 한 실제 RL path의 함수/계약과 붙여 둔다.

```text
RLHFDataset row shape
WebOsGymToolAgentLoop._init_web_agent_data()
WebOsGymToolAgentLoop._handle_pending_state()
WebOsGymLoopMixin._execute_web_osgym_tool_calls()
WebOsGymLoopMixin._finalize_with_web_osgym_reward()
WebOsGymTrajectoryLogger
```

현재 구현상 collector에는 두 view가 있다.

```text
execution/API view:
  provider-compatible messages
  image_url payload
  no historical reasoning_content in API input
  normalized server actions

training/storage view:
  HPT-compatible tau_messages
  tool role observations
  reasoning_content preserved
  structured tool_calls preserved
```

`reasoning_content`는 저장용 `tau_messages`에는 보존하지만, 다음 Qwen API request history에는 다시 넣지 않는다. OpenAI-compatible input message의 표준 필드가 아니므로 multi-turn API request에서 거절되거나 provider-specific 오동작을 만들 수 있기 때문이다.

## Collection Pipeline

1. API connectivity smoke

   ```text
   input:
     one short system/user message

   expected:
     qwen3.7-max-2026-06-08 returns assistant message
     response exposes reasoning_content or equivalent visible reasoning
   ```

2. Tool-call shape smoke

   ```text
   tools:
     CLICK
     TYPING
     PRESS

   expected:
     finish_reason="tool_calls" path works
     raw tool_calls can be normalized for WebOSGym action execution
   ```

3. Source row selection

   ```text
   priority:
     deterministic short tasks
     clear reward criteria
     intact task_id/tools_kwargs
     task_id exists in currently running Surfgym task file
   ```

4. Teacher environment rollout

   ```text
   source RL row
     -> build original task prompt + WebOS system prompt
     -> create WebOSGym session from tools_kwargs
     -> append initial screenshot/observation as tool message
     -> call Qwen3.7-Max with current API transcript and tool schemas
     -> preserve reasoning_content/content/tool_calls in candidate record
     -> normalize tool_calls for WebOSGym server execution
     -> execute action through WebOSGym
     -> append actual next observation as tool message
     -> repeat until success, failure, or max turns
   ```

5. Human curation

   Candidate trajectory는 자동으로 final `tau*`가 되지 않는다. 검수 통과한 것만 `tau_messages`로 승격한다.

   ```text
   accepted criteria:
     same prompt/task_id as source row
     valid assistant/tool/result ordering
     actions actually executed in WebOSGym
     task-relevant progress
     positive reward or explicit human useful judgment
     no malformed tool-call text
     no secret/private content
   ```

   Repair는 formatting cleanup까지만 허용한다. action/result 의미를 사람이 새로 만들어 넣으면 environment-derived `tau*` 성질이 약해진다.

   Failed candidate를 재수집할 때는 collection-only teacher guidance를 제한적으로 사용할 수 있다. 목적은 Qwen3.7-Max에게 Surfgym spreadsheet evaluator가 민감하게 보는 일반적 계약을 상기시키는 것이지, 정답 action이나 cell value를 주입하는 것이 아니다.

   ```text
   allowed:
     generic spreadsheet evaluator reminders
     task-family-level ambiguity reminders
     final screenshot self-check before DONE

   not allowed:
     task-specific answer leakage
     exact target cell values copied from evaluator
     guidance text saved into supervised tau_messages
     broad prompt bloat that changes normal agent behavior
   ```

   이 guidance는 teacher API request의 기존 system prompt 뒤에 덧붙이고, 최종 SFT `tau_messages`에는 저장하지 않는다. 대신 candidate metadata에는 `teacher_guidance_id`와 짧은 rationale만 남긴다. 학습 시 student는 원래 WebOS prompt와 observation만 보므로, guidance가 없으면 성립하지 않는 trajectory는 reject한다.

   현재 reward `0.0` 샘플 전체에서 추출된 v1 guidance theme:

   ```text
   spreadsheet_retry_precision_v1:
     You are completing spreadsheet tasks where the final state may be checked
     exactly. Before acting, convert the instruction into a small checklist of
     required ranges, value types, formatting/styling properties, formulas or
     displayed values, rounding/spacing/unit requirements, and cells that must
     remain unchanged.

     While working:
     - Treat words such as rate, ratio, difference, format, style, fill, font,
       numeric value, displayed text, unit, and rounding as precise requirements.
     - Prefer stable cell-by-cell edits or clearly bounded range edits. If a
       multi-cell paste, tab/newline entry, or menu action does not visibly work,
       stop repeating it and switch to a simpler method.
     - Preserve the requested value type and display form. Numeric outputs should
       remain numeric unless text is explicitly requested; text/unit outputs
       should match the requested spelling, spacing, and rounding.
     - Complete every requested output range, including secondary summary or
       derived-result ranges, before considering the task done.
     - After each uncertain action, inspect the screenshot for actual state
       change. If the same action has no effect twice, choose a different route.
     - Call DONE only after the final screenshot visibly satisfies the full
       checklist, not merely after partial progress.
   ```

6. Build unified HPT smoke parquet

   ```text
   final row = source RL row + prompt_uid + tau_messages
   ```

7. Pre-run validation

   ```text
   resolve surfgym/scripts/config.json task_file_path
   assert HPT parquet task_ids are subset of resolved Surfgym task file task_ids
   HptTauStore.from_parquet(data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet)
   RLHFDataset -> collate_fn preserves prompt_uid and tau_messages
   HptSftPayload validates every non-null tau_messages
   HptTauToAgentLoopOutputAdapter materializes accepted tau_messages
   DataProto.check_consistency passes for SFT materialized rows
   ```

8. HPT smoke runs

   Force SFT route first:

   ```text
   async_hpt.gamma=1.0
   WEBGYM_HPT_DATASET_DIR=data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing
   trainer.total_epochs=1
   trainer.val_before_train=False
   trainer.test_freq=-1
   trainer.save_freq=-1
   trainer.logger=['console']
   ```

   검증 목표는 tau lookup, SFT route selection, `tau* -> DataProto` materialization, SFT detach-reference loss path, missing tau fallback warning/metric이다.

   Then mixed route:

   ```text
   async_hpt.gamma=0.0 or small threshold-driven value
   ```

   검증 목표는 generated RL row와 SFT row의 공존, `prompt_uid`/`uid` 분리, mixed `DataProto` consistency, HPT monitoring metric 노출이다.

## Budget And Sampling Policy

Tau collection은 빠른 benchmark가 아니라 검수 가능한 teacher trajectory를 얻기 위한 작업이다. 따라서 기본 budget은 넉넉하게 잡되, 반복 클릭이나 무진전이 관찰되면 candidate를 reject한다.

```text
API/tool smoke:
  max_turns = 5-8
  max_tokens = 1024-2048

curated collection:
  max_turns = 24
  max_tokens = 4096
  temperature = 0.1-0.2

failed-candidate retry:
  max_turns = 36
  max_tokens = 4096
  temperature = 0.1
  teacher_guidance_id = spreadsheet_retry_precision_v1
```

`max_tokens`는 reasoning/action coupling을 보존하기 위한 budget이고, `max_turns`는 recovery 기회를 주기 위한 budget이다. 둘 다 자동 accept 기준이 아니다. `DONE`도 자동 accept가 아니며, 최종 reward와 screenshot 검수, 그리고 HPT materialization 검증이 필요하다.

Sampling은 Surfgym spreadsheet task의 `complexity` field를 1차 proxy로 사용한다. 이는 task 생성 시 `complexity = end - start`로 계산되며, 실제 UI action 수와 1:1로 같지는 않다. 현재 로컬 환경은 2.2 TiB RAM과 8 x NVIDIA B200 수준이라 high-complexity sample을 메모리 때문에 뒤로 미룰 필요는 없다. 더 중요한 제약은 Qwen3.7 teacher success rate, trajectory quality, HPT materialization correctness, API latency/cost, family bias다.

```text
RL parquet high-complexity distribution:
  complexity >= 6: 105 tasks
  6: 37, 7: 26, 8: 17, 9: 11, 10: 7, 11: 4, 12: 2, 13: 1

curated v0 target:
  complexity 6: 8-10 accepted tau*
  complexity 7-8: 6 accepted tau*
  complexity 9-10: 3-4 accepted tau*
  complexity 11-13: 1-2 accepted tau*
  complexity 1-3 anchors: 4-6 accepted tau*
```

Task selection should balance complexity and family coverage. High-complexity candidates are concentrated around `calculate_revenue`, `calculate_profit`, `recognize_pass_fail`, `calculate_total`, `manager_lookup`, and `table_create`.

## Current Artifacts And Results

API connectivity, reasoning capture, and tool-call shape have been verified against `qwen3.7-max-2026-06-08`. The live Surfgym task file for the current RL parquet is spreadsheet, not word:

```text
source RL parquet:
  /NHNHOME/OSWorld/data/webgym_rl/train.parquet

resolved Surfgym task file:
  /NHNHOME/OSWorld/surfgym/packages/surfgym-task/src/surfgym_task/data/spreadsheet/out/augmented.jsonl
```

Initial smoke produced two accepted tau* rows and one missing-tau fallback row. That small 3-row parquet has now been superseded by the expanded mixed smoke dataset and removed from the working tree.

```text
raw smoke:
  /NHNHOME/OSWorld/.tmp/qwen37_tau_smoke_rl_parquet_20260613/tau_trajectories.jsonl

retained unified smoke parquet:
  /NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet
  /NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/val.parquet

covered tau rows:
  tau_smoke_spreadsheet_bold_header_1_2
  tau_smoke_spreadsheet_calculate_product_prices_1_2

representative missing tau fallback rows:
  qwen37_tau_missing:spreadsheet_annual_change_rate_1_2
  qwen37_tau_missing:spreadsheet_bgcolor_column_1_2
```

`tau_messages` is stored as a JSON string column, not a pyarrow nested column. This avoids fragile nested schemas for mixed `content` shapes and structured `tool_calls.function.arguments`; `HptTauStore.from_parquet()` decodes it at load time and treats null/empty values as missing tau.

The first HPT smoke reached actor update with mixed SFT/RL rows:

```text
launcher:
  WebOSWorld/run_smoke_qwen35_webgym_fully_async_hpt_tool_veomni.sh

rollout dump:
  logs/rollout_data/smoke_qwen35_webgym_fully_async_hpt_tool_veomni_20260614_015834/1.jsonl

route summary:
  hpt/num_sft_routed = 2
  hpt/num_rl_routed = 2
  hpt/missing_tau_count = 2

assembled batch:
  rows = 18
  composition = 2 SFT singleton rows + 2 RL rollout groups * 8 rows
  multi_modal_image_count = 98
  multi_modal_tensor_mib = 4685.63
```

No `DataProto` consistency error, shape mismatch, CUDA OOM, or materialization exception appeared in the 1-step smoke path. At this first 1-step stage, HPT loss scalar visibility was still pending because the run stopped after the first actor update before metric aggregation flushed.

Expanded mixed HPT smoke was then run with all currently strict accepted tau* rows plus missing-tau fallback rows:

```text
dataset:
  /NHNHOME/OSWorld/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing/train.parquet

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

This validates the data-level coverage contract: every row with `tau_messages` was routed/materialized as SFT when the gate selected SFT, and every row with `tau_messages=None` produced the expected missing-tau warning/metric and fell back to RL. The trainer consumed 48 of 50 `RolloutSample`s because `required_samples=4` and `50 % 4 != 0`; the remaining 2 were RL fallback samples left at queue termination, not a materialization failure.

HPT loss metric visibility is now confirmed in the expanded smoke. The run logged `actor/hpt/sft_loss_component`, `actor/hpt/rl_loss_component`, `actor/hpt/sft_response_token_count`, and `actor/hpt/sft_nll`. The SFT path also reached backward/update and checkpoint save. A new data-quality guard is needed before scaling: at least one SFT row produced `response_length/max=66990`, which is above the current smoke `data.max_response_length=51200`. Accepted tau* should therefore pass processor-based length/image-budget preflight, or be filtered/assigned a larger explicit budget before longer HPT runs.

Curated v0 collection:

```text
output:
  /NHNHOME/OSWorld/data/webgym_tau_assets/qwen37_curated_v0_20260614

attempted:
  25 tasks

strict accepted:
  14 tasks

failed or suspicious:
  11 tasks
```

Strict acceptance means `reward == 1.0`, `terminated == True`, and `termination_reason == "model_done"`. The initial `spreadsheet_calculate_revenue_and_summarize_1_9` had `reward=1.0` but `terminated=False`, so it was treated as suspicious and retried.

Retry with `spreadsheet_retry_precision_v1`:

```text
output:
  /NHNHOME/OSWorld/data/webgym_tau_assets/qwen37_retry_precision_v1_20260614

target:
  11 failed/suspicious tasks from curated v0

settings:
  max_turns = 36
  max_tokens = 4096
  temperature = 0.1
  parallel = 5
  teacher_guidance_id = spreadsheet_retry_precision_v1

jsonl completed:
  9

strict accepted:
  4

api quota failures:
  2
```

New strict accepted retry candidates:

```text
spreadsheet_calculate_revenue_and_summarize_1_13
spreadsheet_calculate_revenue_and_summarize_1_9
spreadsheet_represent_values_in_thousands_and_millions_1_7
spreadsheet_table_create_1_8
```

Remaining non-accepted retry outputs:

```text
spreadsheet_annual_change_rate_1_2       reward=0.0, model_done
spreadsheet_bgcolor_column_1_2           reward=0.0, model_done
spreadsheet_calculate_profit_margin_1_7  reward=0.0, model_done
spreadsheet_calculate_profit_margin_1_9  reward=0.0, model_done
spreadsheet_calculate_revenue_and_summarize_1_11 reward=0.0, max_turns=36
```

Retry tasks that failed due to provider quota, not collector logic:

```text
spreadsheet_format_date_1_2
spreadsheet_split_date_components_1_7

error:
  DashScope/OpenAI-compatible 429 insufficient_quota
```

The retry guidance did not leak into stored SFT data:

```text
checked_jsonl = 9
guidance_leaks = []
```

Current accepted tau* count from these two rounds is 18 strict candidates: 14 from curated v0 plus 4 retry successes.

## Findings And Guardrails

1. Task-file alignment is mandatory. RL parquet task ids must be a subset of the task file resolved from `surfgym/scripts/config.json`; when reusing a live server, also check that gateway/wavepool were launched with the expected config.

2. Candidate collection must preserve the distinction between storage view and API/execution view. Stored `tau_messages` are HPT-compatible transcript rows; provider API messages may need image URLs and must not include historical `reasoning_content`.

3. Teacher guidance is collection-only. `spreadsheet_retry_precision_v1` is appended to the teacher API system prompt to improve failed-task retries, but it must not be written into final `tau_messages`. This was verified on retry outputs.

4. Tool execution must mirror existing RL semantics. Teacher coordinates remain normalized in saved tool calls, while server execution scales them to screenshot pixels. Key aliases such as `Return`, `return`, and `enter` are normalized to Playwright-compatible names only for execution.

5. Spreadsheet evaluator exactness is a real failure mode. Some reward-0 candidates were semantically close but failed due to value type, display precision, fill-vs-font styling, or partial completion. Reward alone is not enough; accepted tau* still needs screenshot/manual spot checks and materialization validation.

6. Provider quota is now a practical collection bottleneck. Retry failures for `spreadsheet_format_date_1_2` and `spreadsheet_split_date_components_1_7` were API `429 insufficient_quota`, not environment or collector failures.

7. Accepted tau* must pass processor-based budget preflight before longer HPT runs. The expanded smoke proved the path works, but also showed an overlong SFT response (`response_length/max=66990`) relative to the current `data.max_response_length=51200`. This should be handled explicitly by filtering, truncation rejection, or a larger configured budget; it should not remain an accidental side effect of dynamic materialization.

8. RL branch gradient requires a mixed-success prompt group. In the expanded smoke, RL-only batches often had zero actor loss because all 8 rollouts for a prompt had identical reward, making GRPO advantage zero. This is not a tau* collection failure, but future smoke data should include at least one prompt where `rollout.n=8` produces mixed success/failure if the goal is to observe non-zero RL gradients.

## Candidate Record

Candidate JSONL에는 검수와 재현에 필요한 최소 정보만 남긴다. API key, cookies, secrets, credential, raw provider response는 기록하지 않는다. Screenshot은 local image path로만 참조한다.

```json
{
  "prompt_uid": "...",
  "task_id": "...",
  "instruction": "...",
  "request_id": 123,
  "tau_messages": [],
  "actions": [],
  "reward": null,
  "terminated": false,
  "termination_reason": null
}
```

`teacher_guidance_id`는 collection metadata로만 다룬다. 최종 `tau_messages` 안에 guidance text가 들어가면 실패로 본다.

## Known Risks

1. Tool-call serialization may drift from the student Qwen3.5 chat template.
   - Mitigation: every accepted sample must pass `HptSftPayload -> HptTauToAgentLoopOutputAdapter -> AgentLoopOutput/DataProto` validation before scaling.
   - Current regression coverage loads the local Qwen3.5 processor and verifies processor-expanded multimodal materialization through `AgentLoopWorker.materialize_raw_outputs_sync()`.

2. API quota can interrupt collection mid-run.
   - Mitigation: treat `429 insufficient_quota` as retry-later, not as a bad trajectory. Keep per-task output directories isolated so successful candidates survive partial runs.

3. Some reward-0 failures are teacher competence/evaluator-contract failures, not budget failures.
   - Mitigation: do not keep retrying blindly. Use final screenshot review and task-family analysis before deciding whether to retry, reject, or use different generic guidance.

4. Candidate trajectories may look plausible but not be environment-derived.
   - Mitigation: only accept trajectories produced by actual `state -> action -> next state` execution, with tool observations captured after each action.

## Non-Goals For First Smoke

- Unbounded large-scale teacher generation.
- Automatic semantic repair of failed trajectories.
- Declaring training-quality tau* coverage complete.
- Multi-demo per prompt.
- Changing HPT actor loss, gate, queue, or trainer logic.

## Success Criteria

```text
small HPT parquet exists with original RL rows + prompt_uid + optional tau_messages
non-null tau_messages are verified through HPT materialization
at least one SFT-forced HPT run reaches actor update
at least one missing tau row falls back to RL route with visible logging/metric
no DataProto consistency error appears in the smoke path
no OpenAI/DashScope key confusion is introduced
```

현재 달성 상태:

```text
done:
  small unified HPT parquet exists
  expanded 50-row unified HPT parquet exists
  covered tau rows materialize through real Qwen processor
  SFT route reaches actor update in real smoke
  missing tau row falls back to RL route with visible log/metric
  no DataProto/shape/OOM error in the 1-step smoke path
  no DataProto/shape/OOM error in the expanded 50-row smoke path
  HPT loss scalar visibility is confirmed in logger/wandb
  retry guidance is applied only to teacher API system prompt
  retry guidance does not leak into stored tau_messages
  18 strict accepted tau* candidates are available across current collection rounds

pending:
  clean smoke termination with matched step/sample budget, e.g. total rollout samples divisible by required_samples=4
  processor-based tau* response length and image budget preflight before longer runs
  RL branch gradient smoke with at least one mixed-success rollout group
  retry quota-failed tasks after API quota recovers
  longer HPT run stability after overlong tau* handling is explicit
```
