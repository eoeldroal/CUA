# Agentic VLM Integration

Preferred integration strategy for tool-using VLM evaluation in this fork.
Companion guide: [ToolFormatAlignment.md](/NHNHOME/OSWorld/VLMEvalKit/docs/en/ToolFormatAlignment.md)

## Goal
- Keep VLMEvalKit as the benchmark driver.
- Move multi-turn tool execution outside VLMEvalKit whenever possible.
- Reuse existing dataset, prompt, evaluation, and result-tracking logic.

## Preferred Architecture

Three layers:

1. `VLMEvalKit`: builds samples, stores predictions, runs evaluation.
2. `ARM_thinker`: wrapper that runs the multi-turn agent loop.
3. `sglang` model server: serves the VLM and owns GPU parallelism.

Flow: dataset sample -> `ARM_thinker.generate(...)` -> agent loop -> final
answer -> `prediction`, with optional trace in `extra_records`.

## ARM_thinker Rules

`ARM_thinker` is the preferred wrapper when the benchmark needs real tool use.
For prompt/parser/schema differences against the DeepEyes training path, read [ToolFormatAlignment.md](/NHNHOME/OSWorld/VLMEvalKit/docs/en/ToolFormatAlignment.md).

Use it through config-based model definitions instead of editing stock preset
names in `vlmeval/config.py` for local experiments.

Required config fields:

- `class: "ARM_thinker"`
- `mode: "agent"`
- `agent_repo_root`: path to the ARM-Thinker clone
- `model`: model id exposed by the serving backend
- `api_base`: full OpenAI-compatible chat completions endpoint
- `key`: serving API key
- `tool_config_path`: YAML file that defines available tools

Useful runtime fields:
- `max_round`
- `max_tool_response_length`
- `temperature`, `max_tokens`, `retry`, `timeout`
- `extra_pt`
- `use_role_tool`
- `system_template_type`

Current local path conventions:
- `agent_repo_root` is currently `/NHNHOME/OSWorld/external/ARM-Thinker`
- keep Python package work in the `VLMeval` environment

## sglang Direction

For the current workstream, prefer:

- `sglang` as the VLM serving backend
- `ARM_thinker` as the multi-turn wrapper
- `VLMEvalKit` as the benchmark driver

Initial recommendation for the prompt/tool format:

- `use_role_tool: false`
- `system_template_type: "CommonSystemTemplate"`
- use `extra_pt` to explicitly require:
  - `<think>...</think>` for reasoning
  - `<tool_call>...</tool_call>` for one tool call per turn
  - `<answer>...</answer>` for the final answer

Do not assume that VLMEvalKit should use `torchrun` to exploit all GPUs for agentic evaluation. In this setup, multi-GPU scaling belongs to the `sglang` server, not to the VLMEvalKit launcher.

## sglang Bring-Up Order

When using `sglang` with `ARM_thinker`, validate the serving stack in this
order:

1. confirm the `sglang` package itself is installed and the `sglang serve`
   entrypoint works
2. launch a single-GPU server for the target model
3. confirm the OpenAI-compatible endpoints respond:
   - `/v1/models`
   - `/v1/chat/completions`
4. only then attempt multi-GPU scaling
5. only after serving is stable, connect `ARM_thinker`

Do not start with router or multi-GPU DP setup until single-GPU `serve` is healthy.

## sglang Router Guidance

Do not treat `sglang_router` as required for the first integration pass.

- If `sglang_router.launch_server` fails at import time, treat it as a package
  compatibility problem and fall back to plain `sglang serve`.
- Do not spend time on router-based DP until plain `serve` works for the target model.

## Qwen3-VL-2B-Thinking Bring-Up Notes

The current local target is unusually sensitive to backend defaults. Avoid
auto-detection during bring-up and use explicit multimodal/backend flags.

Recommended first-pass validation flags:

- `--enable-multimodal`
- `--attention-backend triton`
- `--mm-attention-backend triton_attn`
- `--model-impl transformers`
- `--disable-overlap-schedule`
- `--cuda-graph-max-bs 32`
- `--mem-fraction-static 0.5`

These values are for conservative bring-up only. They are not the preferred
long-running settings on a large-memory machine.

Recommended environment variables for this environment:

- `SGLANG_NUMA_BIND_V2=0`
- `SGLANG_ENABLE_TORCH_INFERENCE_MODE=1`
- explicit cache dirs for `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, and `TORCH_EXTENSIONS_DIR`

Recommended debug variables while stabilizing the server:

- `PYTHONFAULTHANDLER=1`
- `TORCH_SHOW_CPP_STACKTRACES=1`

Working single-GPU validation recipe:

```bash
export SGLANG_NUMA_BIND_V2=0
export SGLANG_ENABLE_TORCH_INFERENCE_MODE=1
export TORCHINDUCTOR_CACHE_DIR=/path/to/cache/torchinductor
export TRITON_CACHE_DIR=/path/to/cache/triton
export TORCH_EXTENSIONS_DIR=/path/to/cache/torch_extensions
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1

CUDA_VISIBLE_DEVICES=0 \
sglang serve \
  --model-path /path/to/Qwen3-VL-2B-Thinking \
  --host 0.0.0.0 \
  --port 30000 \
  --trust-remote-code \
  --enable-multimodal \
  --model-impl transformers \
  --attention-backend triton \
  --mm-attention-backend triton_attn \
  --disable-overlap-schedule \
  --disable-piecewise-cuda-graph \
  --cuda-graph-max-bs 32 \
  --mem-fraction-static 0.5 \
  --log-level debug
```

Validated local status:

- this recipe has been observed to load weights, allocate KV cache, start the HTTP server, and complete at least one image request end to end
- keep the flags unchanged while moving to the next scaling step
- cache-dir variables are mainly for reproducibility and cache stability

If scheduler initialization fails again, keep the test on a single GPU and
treat it as a serving/runtime compatibility issue before any `dp-size=8`
debugging.

## Proven 8-GPU Launch Shape

For current local runs, the most reliable 8-GPU pattern is to keep the launch
shape that already succeeded for the direct-RL checkpoint and only swap the
checkpoint path first.

Observed successful properties of that launch:

- use `sglang serve`, not a different entrypoint mix
- keep `--tp-size 1 --dp-size 8`
- keep `--disable-overlap-schedule`
- keep `--disable-piecewise-cuda-graph`
- keep `--disable-cuda-graph`
- do not force parser flags unless required by a regression investigation
- avoid introducing extra context/prefill/memory flags until the same launch
  shape is reproduced on the new checkpoint

Important local lesson:

- if a new checkpoint fails while a previous checkpoint succeeded, do not
  change launch shape and checkpoint at the same time
- first retry with the previously successful launch shape and only replace
  `--model-path`

Current practical rule for shared machines:

- when the retrieval server is alive on GPUs 6 and 7, prefer
  `--mem-fraction-static 0.7`
- on a dedicated machine, it is reasonable to allow a higher fraction after
  the server is stable

Recommended 8-GPU command template:

```bash
export SGLANG_NUMA_BIND_V2=0
export SGLANG_ENABLE_TORCH_INFERENCE_MODE=1
export TORCHINDUCTOR_CACHE_DIR=/NHNHOME/OSWorld/.cache/torchinductor
export TRITON_CACHE_DIR=/NHNHOME/OSWorld/.cache/triton
export TORCH_EXTENSIONS_DIR=/NHNHOME/OSWorld/.cache/torch_extensions
export PYTHONFAULTHANDLER=1
export TORCH_SHOW_CPP_STACKTRACES=1

mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
sglang serve \
  --model-path /path/to/checkpoint \
  --host 0.0.0.0 \
  --port 30000 \
  --trust-remote-code \
  --enable-multimodal \
  --attention-backend triton \
  --mm-attention-backend triton_attn \
  --disable-overlap-schedule \
  --disable-piecewise-cuda-graph \
  --disable-cuda-graph \
  --cuda-graph-max-bs 32 \
  --mem-fraction-static 0.7 \
  --tp-size 1 \
  --dp-size 8 \
  --log-level debug
```

## Scaling Rule

For this workstream, do not scale to 8 GPUs until all of the following are
true on a single GPU:

- `sglang serve` starts successfully
- `/v1/models` is reachable
- at least one image request succeeds end to end
- the model emits the expected reasoning/tool-call format

Only after that should the same serving flags be reused with:

- `--tp-size 1`
- `--dp-size 8`

Do not mix architecture changes with GPU-scaling changes in the same step.

## DP Port Allocation

Observed 8-GPU failure mode:

- single-node `dp-size>1`, `tp-size=1`, `enable_dp_attention=false`
  launches multiple independent worker groups
- each worker opens its own `torch.distributed` TCPStore
- random free-port selection can still race and produce `EADDRINUSE`

Current local fix:

- assign deterministic TCPStore ports per `dp_rank`
- use a fixed block derived from the serve port
- with `--port 30000`, the default worker ports become `31000..31007`
- with explicit `--nccl-port 32000`, the worker ports become `32000..32007`
- use `127.0.0.1` rather than `0.0.0.0` for these single-node worker stores

This fix is intentionally narrow. It only targets the local non-DP-attention
single-node DP path and does not change multi-node or DP-attention routing.

## Validated 8-GPU DP Status

Observed local status after the deterministic DP port fix:
- all 8 DP workers can initialize and allocate KV cache
- the top-level server can reach `Application startup complete`
- `/model_info` and image-bearing `/v1/chat/completions` requests can complete successfully
- worker startup is asynchronous, so interleaved DP logs are expected

Current local note:

- do not assume long-term serving must keep `--model-impl transformers` or `--mem-fraction-static 0.5`
- those flags were useful during bring-up isolation, but the current workstream may continue without forcing them once the serving path is otherwise stable
- the current remaining blocker is tool-call alignment rather than serving or DP infra
- the fine-tuned DeepEyes checkpoint can reach real tool dispatch and `tool_call_count=1`; remaining issues are final-format details, not basic serving or parser availability

## Image Zoom Tool

Prefer a benchmark-local zoom tool module for current evaluation runs:

- tool config:
  [image_zoom_in_tool_benchmark.yaml](/NHNHOME/OSWorld/VLMEvalKit/image_zoom_in_tool_benchmark.yaml)
- implementation:
  `/NHNHOME/OSWorld/VLMEvalKit/vlmeval/agent_tools/image_zoom_in_tool.py`

Expected behavior:

- the tool stores the original image once per instance
- each tool call crops from the original image
- the tool returns the cropped image plus a text response

Do not change the first version to "crop from the previous crop" unless the
benchmark explicitly requires it.

## Bounding Box Contract

For the zoom tool, the model must emit:

- `bbox_2d = [x1, y1, x2, y2]`

Rules:

- absolute pixel coordinates
- coordinates are always defined on `original_image`
- do not use normalized `0..1` coordinates
- do not use `0..1000` GUI-style coordinates
- do not use coordinates relative to a previous crop

The current zoom tool also rejects very small boxes. Assume a minimum crop size
constraint exists and avoid prompting the model to emit tiny boxes.

## Prompting Rules

When adding or changing the agent prompt:

- make the "original image coordinates" rule explicit
- allow repeated zoom calls across turns, but keep one tool call per turn by default
- require a final answer tag once no more tool calls are needed
- keep tool instructions separate from benchmark question text when possible

If a prompt change is only needed for one model family or serving backend,
prefer a wrapper-specific config or adapter over dataset-level rewrites.

## Result Handling

Keep the evaluator contract unchanged:

- final benchmark answer goes to `prediction`
- tool traces go to `extra_records`
- when vendored `ARM-Thinker/verl` tool contracts drift from the benchmark
  contract, prefer a benchmark-local tool module plus a separate YAML

## Exact-Match Re-Scoring Policy

For the current local `VStarBench` and `HRBench` workflow, prediction files are
the source of truth. Rebuild comparison tables from the saved prediction
`.xlsx` files rather than reusing judge result files.

Current exact-match workflow:

1. keep the original prediction `.xlsx`
2. reopen that file in the `VLMeval` environment
3. run dataset evaluation again with `model='exact_matching'`
4. build summary tables from the regenerated `_acc.csv`

This keeps the inference run fixed while allowing judge-free rescoring later.

## Partial `@4` Policy

When only existing runs are available, use the following terminology
explicitly:

- `sample@4`: four independent inference runs for the same benchmark/model
- `cycle@4`: one `HRBench` run with `cycle_category = 0..3`
- `partial EM`: a table that mixes exact-match rescoring of existing
  predictions with incomplete `@4` coverage

Current local rule:

- `HRBench4K` and `HRBench8K` existing runs can be aggregated into `mean@4`
  and `best@4` from `cycle_category = 0..3`
- `VStarBench` existing runs are currently single-sample only, so `mean@4`
  and `best@4` are partial unless three additional reruns are added

This means the fast local table is a `cycle@4` proxy for `HRBench`, not a
strict four-rerun `sample@4` result.

## Current Partial EM Snapshot

Current exact-match partial table from saved predictions:

| Model | VStar mean@4 | VStar best@4 | HRBench4K mean@4 `all / cross / single` | HRBench4K best@4 `all / cross / single` | HRBench8K mean@4 `all / cross / single` | HRBench8K best@4 `all / cross / single` | Existing Coverage |
|---|---:|---:|---|---|---|---|---|
| Base 2B + tool | `58.64` | `58.64` | `62.88 / 50.75 / 75.00` | `64.50 / 52.00 / 79.00` | `54.13 / 44.00 / 64.25` | `61.00 / 52.00 / 70.00` | `VStar 1/4`, `HR 4/4` |
| SKD+RL 2B + tool | `65.97` | `65.97` | `66.63 / 53.00 / 80.25` | `68.50 / 55.00 / 82.00` | `59.63 / 51.50 / 67.75` | `63.50 / 55.00 / 74.00` | `VStar 1/4`, `HR 4/4` |
| OPKD+RL 2B + tool | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | `existing 없음` |
| Direct-RL 2B + tool | `62.30` | `62.30` | `65.25 / 54.50 / 76.00` | `70.00 / 60.00 / 80.00` | `58.88 / 48.50 / 69.25` | `61.00 / 50.00 / 75.00` | `VStar 1/4`, `HR 4/4` |

Interpretation:

- `SKD+RL` is the strongest current `HRBench` mean@4 model in the partial EM
  table
- `Direct-RL` has a strong `best@4` profile on `HRBench`
- `VStarBench` values above are still partial because existing coverage is
  `1/4`

## Execution Guidance

- use `run.py --config ...`
- prefer config-defined `ARM_thinker` models
- enable `SPLIT_THINK=True` and `PRED_FORMAT=tsv`
- stabilize the agent wrapper and tool contract before pushing concurrency
- follow existing `VLMEvalKit` paths first; prefer `CustomMCQDataset` plus a
  small TSV under `LMUDataRoot()` for early pilots
- for plain no-tool baselines, prefer `LMDeployAPI` or `--base-url` instead of routing through `ARM_thinker`
- if a direct smoke script and `run.py` disagree, debug the pipeline
  difference before expanding the implementation surface

Recommended launch/eval wrappers for repeated local runs:

- [launch_arm_thinker_sglang_server.sh](/NHNHOME/OSWorld/VLMEvalKit/scripts/launch_arm_thinker_sglang_server.sh)
- [run_arm_thinker_eval.sh](/NHNHOME/OSWorld/VLMEvalKit/scripts/run_arm_thinker_eval.sh)

These wrappers are intentionally thin:

- the server wrapper keeps the proven direct-RL `sglang serve` launch shape by
  default
- the eval wrapper mirrors the existing `nohup bash -lc 'cd VLMEvalKit && python run.py ...'`
  pattern
- change checkpoint/config/work-dir first, not the whole execution recipe

## Current Known Blockers

- do not use `sglang_router` as the first bring-up path in this environment
- plain `sglang serve` with explicit backend has already been observed to start successfully on a single GPU
- only after reproducing that stable path should multi-GPU scaling be attempted

## Current Pilot Status

- `run.py --config` works with `CustomMCQDataset` plus a small TSV under `LMUDataRoot()`
- the benchmark-local zoom tool removes the previous `image parameter is missing` failure in the `run.py` path
- a `VStarBench` pilot with 48 samples, `api_nproc=16`, `judge_api_nproc=16`, judge `gpt-4o-mini`, infer fail rate `0/48`, judge fail rate `0/48`, and overall accuracy `29/48 = 60.42%`
- judge-free exact results from prediction `.xlsx` files currently compare base 2B + tool vs trained 2B + tool vs direct-RL 2B + tool as:
  - `VStarBench 58.64 / 65.97 / 62.30`, `HRBench4K 63.00 / 66.63 / 65.25`, `HRBench8K 54.12 / 59.63 / 58.88`
- current comparison should exclude `ScreenSpot_Pro_*`; those GUI click tasks are not comparable to the MCQ/tool-use runs above
- current local policy for `VStarBench`, `HRBench4K`, and `HRBench8K` is judge-free `exact_matching` after deterministic normalization of wrapped predictions and `<answer>...</answer>` tags

## What Not To Do

- Do not rewrite benchmark evaluators unless scoring truly depends on the tool trajectory.
- Do not move the full agent runtime into VLMEvalKit by default.
- Do not overload `vlmeval/config.py` with one-off local experiment presets when a `--config` file is sufficient.
- Do not assume GUI-style coordinate tasks and true tool-using agent tasks are the same thing.
