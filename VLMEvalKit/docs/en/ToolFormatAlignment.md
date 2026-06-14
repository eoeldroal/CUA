# Tool Format Alignment

Companion guide for
[AgenticVLMIntegration.md](/NHNHOME/OSWorld/VLMEvalKit/docs/en/AgenticVLMIntegration.md).
Use this guide when comparing or changing tool-call prompt contracts, tool
schemas, or parser expectations.

## Scope

This guide compares:

- the current `VLMEvalKit + ARM_thinker + sglang` experiment path
- the `DeepEyes` training/rollout path under `WebOSWorld/DeepEyes`

It is about tool-call formatting only. It is not the place for serving,
parallelism, or benchmark-driver rules.

## Short Answer

The two paths are **not identical**, but they are **close enough that they
should be treated as the same family of tool format**.

What is the same:

- tool-call tags: `<tool_call>...</tool_call>`
- tool-response tags: `<tool_response>...</tool_response>` in the multi-turn
  rollout family
- parser family: `HermesToolParser`
- tool payload shape: JSON object with `name` and `arguments`

What is different:

- how strongly the format is enforced in the model prompt
- where the format is injected
- whether the conversation is serialized by a custom chat template or by a
  lighter API wrapper prompt

## Current ARM_thinker Path

The current experiment path is:

1. `VLMEvalKit` builds the sample
2. `ARM_thinker` wraps the external agent
3. `sglang` serves the model

Tool-format guidance comes from:

- `CommonSystemTemplate` inside `ARM-Thinker`
- `extra_pt` appended by the wrapper config
- the served Qwen3-VL tokenizer chat template when `add_generation_prompt=True`

Current prompt stack for one benchmark sample:

1. dataset prompt from `ImageMCQDataset.build_prompt()`
2. wrapper-added `extra_pt` appended to the last user text
3. `ARM-Thinker` system prompt with tool schema and `<tool_call>` instructions
4. Qwen3-VL tokenizer chat template, which opens assistant generation with
   `<think>` in the current server path

So the model does not receive only the raw benchmark question. It receives the
benchmark question plus wrapper instructions, tool schema instructions, and the
tokenizer chat-template structure.

Current expectation:

- in the current server path, assistant generation begins with `<think>` from
  the model's default Qwen3-VL chat template
- model should emit `<tool_call>...</tool_call>` outside `<think>`
- the `<tool_call>` body must be a single JSON object
- final answer is expected inside `<answer>...</answer>`

Current parser path:

- `ARM-Thinker` uses `HermesToolParser`
- parser finds `<tool_call>...</tool_call>`
- parser runs `json.loads()` on the inner text

Consequence:

- if the model writes natural language inside the tag, parsing fails
- if the model describes a tool call instead of emitting JSON, parsing fails
- if parsing fails, the tool is not executed and the run ends without tool
  result

Current local status:

- the base local model can still drift into long natural-language output and
  fail tool-call parsing
- the fine-tuned DeepEyes checkpoint can progress one step further: parser can
  succeed and tool dispatch can begin
- after parser success, the next observed failure was an integration bug where
  `ARM-Thinker` did not pass `image` into `image_zoom_in_tool.create()`
- the local wrapper has been patched so zoom-tool create now resolves
  `original_image` by default and also accepts future `image` / `img_idx`
  aliases
- current smoke status on the fine-tuned checkpoint reaches `tool_call_count=1`
  and returns a zoom result image plus a final natural-language answer

## Current Progress Snapshot

Current validated milestones:

- direct `ARM_thinker` smoke with the fine-tuned DeepEyes checkpoint reaches
  parser success, tool dispatch, zoom-tool execution, and a final answer
- a `VStarBench` 2-sample direct smoke reaches `tool_call_count=1` on both
  samples and produces `<answer>A</answer>` / `<answer>C</answer>`
- the `VLMEvalKit` reference path also works through `run.py --config` by using
  a small TSV under `LMUDataRoot()` and `CustomMCQDataset`
- after switching to a benchmark-local zoom tool module in `VLMEvalKit`, the
  `run.py` path no longer shows the old `image parameter is missing` tool error
- a 48-sample `VStarBench` pilot with `api_nproc=16`, `judge_api_nproc=16`,
  and judge model `gpt-4o-mini` completed end to end with `29/48 = 60.42%`
  accuracy
- final comparison tables should be rebuilt from the saved prediction `.xlsx`
  files, not from judge result files, by applying deterministic `<answer>`
  extraction and exact option matching
- exact-match rescoring of saved `HRBench` predictions can be aggregated into a
  `cycle@4` proxy because one run already contains `cycle_category = 0..3`
- existing `VStarBench` runs are still single-sample only, so any current
  `mean@4` or `best@4` value there should be labeled as partial until three
  more reruns are added

Current caveat:

- direct smoke and `run.py` now agree on the tool contract closely enough for
  benchmark pilots
- remaining problems are model-quality and answer-normalization issues, not
  missing image state in the tool path
- current local scoring policy for `VStarBench` and `HRBench` should prefer
  deterministic `<answer>` extraction over LLM-as-judge matching

## Current Empirical Pattern

Current observed benchmark behavior:

- under judge-free tool-attached comparison, the trained 2B tool model
  outperforms the base 2B + tool model on `VStarBench`, `HRBench4K`, and
  `HRBench8K`
- the direct-RL 2B + tool checkpoint sits between those two: stronger than
  base + tool, weaker than the trained 2B continue-RL checkpoint
- the `2B->8B` async SKD chart-only checkpoint still underperforms the 2B
  continue-RL model on `VStarBench`
- tool-attached judge-free results are currently:
  - base 2B + tool: `VStarBench 58.64`, `HRBench4K 63.00`, `HRBench8K 54.12`
  - trained 2B + tool: `VStarBench 65.97`, `HRBench4K 66.63`, `HRBench8K 59.63`
  - direct-RL 2B + tool: `VStarBench 62.30`, `HRBench4K 65.25`, `HRBench8K 58.88`

The likely interpretation is:

- the current tool policy often uses one zoom and then commits
- this helps local attribute reading
- it hurts tasks that need broad scene context or relative-position reasoning

Important correction:

- the original image is not discarded after a zoom call
- the conversation keeps the original image and appends the zoomed image as a
  later user/tool turn
- the current risk is not loss of history, but over-reliance on the latest crop

## DeepEyes Path

The relevant path is driven by:

- [run_qwen3_vl_deepeyes_skd_continue_rl.sh](/NHNHOME/OSWorld/WebOSWorld/DeepEyes/deepeyes_async_skd/run_qwen3_vl_deepeyes_skd_continue_rl.sh)
- [deepeyes_multiturn_grpo.yaml](/NHNHOME/OSWorld/recipe/deepeyes/configs/deepeyes_multiturn_grpo.yaml)
- [tool_agent_loop.py](/NHNHOME/OSWorld/verl/experimental/agent_loop/tool_agent_loop.py)

DeepEyes tool-format guidance comes from:

- a custom chat template in `deepeyes_multiturn_grpo.yaml`
- optional teacher system prompt files such as
  [teacher_system_prompt_chart_tool_use.txt](/NHNHOME/OSWorld/WebOSWorld/DeepEyes/deepeyes_async_skd/teacher_system_prompt_chart_tool_use.txt)

DeepEyes parser path:

- `multi_turn.format: hermes`
- `ToolParser.get_tool_parser(..., "hermes")`
- same `<tool_call>` extraction rule
- same `json.loads()` expectation on the tag body

## Most Important Difference

The main difference is **not the parser**. The parser is effectively the same.

The main difference is **prompt enforcement strength**.

DeepEyes is stricter because:

- the chat template itself teaches the tag structure
- the teacher prompt explicitly warns against fake tool use inside `<think>`
- the teacher prompt explicitly says a visible `<tool_call>` must appear before
  the answer

The current ARM_thinker path is weaker because:

- it relies on `CommonSystemTemplate`
- it relies on `extra_pt` to teach the behavior
- it does not fully inherit the stricter DeepEyes teacher prompt behavior by
  default
- the model can still drift into long natural-language reasoning without ever
  emitting parser-safe JSON

## Tool Schema Comparison

For the current local zoom-tool path, the schemas are aligned enough:

- tool name: `image_zoom_in_tool`
- main argument: `bbox_2d`
- optional argument: `label`

For the current `VLMEvalKit` local config and the DeepEyes recipe config, both
schemas describe `bbox_2d` as `[x1, y1, x2, y2]`.

Rule for current local experiments:

- keep using the local schema contract documented in
  [AgenticVLMIntegration.md](/NHNHOME/OSWorld/VLMEvalKit/docs/en/AgenticVLMIntegration.md)
- treat `bbox_2d` as absolute pixel coordinates on `original_image`

## Failure Interpretation

If a run shows:

- model generation succeeds
- server responds
- parser logs `Failed to decode tool call`
- `tool_call_count == 0`

then the likely conclusion is:

- serving is healthy
- model output reached the parser
- tool-call formatting did not satisfy the parser contract

This is a tool-format alignment issue, not a serving issue.

## Guidance

When adapting the current ARM_thinker experiment toward the DeepEyes contract:

- keep the parser contract fixed first
- only change one layer at a time:
  - prompt wording
  - chat template
  - schema wording
- prefer matching DeepEyes tag discipline before changing parser code
- do not diagnose tool-call parse failures as GPU, DP, or server bugs unless
  the request itself is failing

## Related Guides

- [AGENTS.md](/NHNHOME/OSWorld/VLMEvalKit/AGENTS.md)
- [AgenticVLMIntegration.md](/NHNHOME/OSWorld/VLMEvalKit/docs/en/AgenticVLMIntegration.md)
