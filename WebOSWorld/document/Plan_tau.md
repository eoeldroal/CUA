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

초기 smoke 규모:

```text
train rows: 4
val rows: 2
tau_messages coverage:
  2-4 train rows with curated tau_messages
  at least 1 row with tau_messages=None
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

6. Build unified HPT smoke parquet

   ```text
   final row = source RL row + prompt_uid + tau_messages
   ```

7. Pre-run validation

   ```text
   HptTauStore.from_parquet(data/webgym_hpt_smoke/train.parquet)
   RLHFDataset -> collate_fn preserves prompt_uid and tau_messages
   HptSftPayload validates every non-null tau_messages
   HptTauToAgentLoopOutputAdapter materializes accepted tau_messages
   DataProto.check_consistency passes for SFT materialized rows
   ```

8. HPT smoke runs

   Force SFT route first:

   ```text
   async_hpt.gamma=1.0
   WEBGYM_HPT_DATASET_DIR=data/webgym_hpt_smoke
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

## Generation Budget Policy

초기 reward `0.0`은 직접적으로 max token이나 turn budget이 너무 낮아서 생긴 문제가 아니었다. 더 치명적인 원인은 collector가 기존 RL tool path의 coordinate/key normalization을 우회한 것이었다.

그렇더라도 tau collection에서는 budget을 빡빡하게 잡지 않는다. 목적이 빠른 benchmark가 아니라 검수 가능한 고품질 teacher trajectory이기 때문이다.

권장 기본값:

```text
simple spreadsheet/word smoke:
  max_turns = 8-12
  max_tokens = 2048
  temperature = 0.1-0.2

curated tau collection:
  max_turns = 16-24
  max_tokens = 4096
  temperature = 0.1-0.2

hard navigation / multi-step GUI task:
  max_turns = 24-32
  max_tokens = 4096 or higher if endpoint allows
```

운영 원칙:

- `max_turns`는 충분한 복구 기회를 주기 위한 값이다. 반복 클릭/무진전이 관찰되면 candidate를 reject한다.
- `max_tokens`는 reasoning budget이다. 너무 작으면 reasoning/action coupling이 잘리거나 action이 급해질 수 있다.
- `DONE`은 자동 accept 조건이 아니다. 최종 reward와 screenshot 검수가 우선이다.

현재 smoke에서는 `max_turns=5`, `max_tokens=1024`로도 simple 2 tasks가 reward `1.0`을 받았다. 이 값은 최소 smoke 검증용이며, 본격 collection 기본값으로는 더 넉넉한 budget을 쓴다.

## Current Smoke Status

현재까지 확인한 내용:

1. DashScope OpenAI-compatible endpoint와 `qwen3.7-max-2026-06-08` 호출이 동작한다.
2. 응답 message에 `reasoning_content`가 노출된다.
3. Tool-call 응답도 `finish_reason="tool_calls"` 형태로 정상 반환된다.
4. RL parquet은 spreadsheet task 647개이며, word task file과의 교집합은 0개였다.
5. Spreadsheet task file로 Surfgym gateway/wavepool/fixture를 다시 띄운 뒤 RL parquet task 2개로 live smoke를 수행했다.

최종 live smoke 결과:

```text
output:
  /NHNHOME/OSWorld/.tmp/qwen37_tau_smoke_rl_parquet_20260613/tau_trajectories.jsonl

review:
  /NHNHOME/OSWorld/.tmp/qwen37_tau_smoke_rl_parquet_20260613/review.md

task 1:
  task_id = spreadsheet_bold_header_1_2
  instruction = Make A1 bold.
  reward = 1.0
  visual review = A1 Name is bold; toolbar bold active

task 2:
  task_id = spreadsheet_calculate_product_prices_1_2
  instruction = Enter Average in B5.
  reward = 1.0
  visual review = Average is in B5; selection moved to B6
```

Smoke trajectory shape:

```text
system
user
tool(initial screenshot)
assistant(reasoning_content + tool_call)
tool(next screenshot)
assistant(reasoning_content + tool_call)
...
assistant(reasoning_content + DONE)
```

이 smoke 산출물은 아직 final HPT parquet으로 merge된 것이 아니다. 다음 단계는 source RL row에 `prompt_uid`와 optional `tau_messages`를 붙인 unified HPT parquet을 만드는 것이다.

## Smoke Findings

1. Wrong task file

   처음 Surfgym은 word task file로 떠 있었지만 RL parquet은 spreadsheet task였다. Collection 전에는 selected `task_id`가 현재 task file에 존재하는지 assert해야 한다.

2. Coordinate normalization bug

   Qwen teacher는 system prompt에 맞춰 1000x1000 coordinate를 낸다.

   ```json
   {"name": "CLICK", "arguments": {"coordinate": [59, 128]}}
   ```

   기존 RL path에서는 `WebOsGymTool._normalize_actions()`가 이를 screenshot/browser pixel coordinate로 변환한다. 초기 collector는 `WebOsGymClient.action()`을 직접 호출하면서 이 변환을 우회했고, 논리적으로 맞는 normalized coordinate가 서버에는 잘못된 pixel coordinate로 전달됐다.

   수정 원칙:

   ```text
   candidate tau_messages:
     keep normalized coordinate as teacher emitted it

   server execution:
     scale normalized coordinate to current screenshot pixel size
   ```

3. Key alias normalization bug

   기존 RL path는 `Return`, `return`, `enter` 등을 Playwright key name `Enter`로 정규화한다. 초기 collector는 이 경로도 우회했다.

   수정 원칙:

   ```text
   candidate tau_messages:
     preserve teacher's visible tool call, e.g. key="Return"

   server execution:
     normalize to Playwright-compatible key, e.g. key="Enter"
   ```

4. API view and storage view differ

   저장용 `tau_messages`는 HPT-compatible transcript다. API request messages는 provider-compatible input이다. 이 둘을 혼동하면 collection은 성공해도 HPT materialization이 깨지거나, 반대로 transcript는 좋아 보여도 environment execution이 실제 RL path와 달라진다.

## Candidate Record

Candidate JSONL에는 검수와 재현에 필요한 metadata만 남긴다. API key, cookies, secrets, credential이 포함된 full path, private screenshot payload는 기록하지 않는다.

```json
{
  "prompt_uid": "...",
  "task_id": "...",
  "source_split": "train",
  "source_index": 0,
  "model": "qwen3.7-max-2026-06-08",
  "base_url": "workspace-compatible-endpoint",
  "messages": [],
  "assistant_reasoning": [],
  "raw_model_responses": [],
  "actions": [],
  "observations": [],
  "reward": null,
  "status": "candidate"
}
```

## Known Risks

1. Tool-call serialization may not match the student Qwen3.5 chat template.
   - Mitigation: validate accepted `tau_messages` through `HptTauToAgentLoopOutputAdapter` before collecting many samples.

2. Qwen3.7-Max endpoint/model id may differ by workspace or region.
   - Mitigation: API connectivity smoke before WebOSGym rollout.

3. RL parquet task set and running Surfgym task file can diverge.
   - Mitigation: assert selected `task_id` exists in the running task file.

4. Collector action execution can diverge from existing RL tool semantics.
   - Mitigation: execution adapter must mirror normalized coordinates, key aliases, mouse defaults, and bundled action behavior. Tests should assert server payload shape, not only saved `tau_messages`.

5. Candidate trajectories may be plausible but not environment-derived.
   - Mitigation: only accept trajectories produced by actual `state -> action -> next state` execution.

6. `DASHSCAPE_API_KEY` typo can cause confusion with official `DASHSCOPE_API_KEY`.
   - Mitigation: support both names locally, document `DASHSCOPE_API_KEY` as canonical.

7. Multimodal tau storage can pass collection but fail training materialization.
   - Mitigation: every accepted sample must pass `HptSftPayload -> HptTauToAgentLoopOutputAdapter -> AgentLoopOutput/DataProto` validation before scaling.

## Non-Goals For First Smoke

- Large-scale teacher data generation.
- Automatic repair of failed trajectories.
- Training-quality tau* coverage.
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
