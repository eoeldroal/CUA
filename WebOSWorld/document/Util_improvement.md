# HPT Rollout Utilization Improvement Plan

**Goal:** Improve WebOSGym/HPT rollout GPU utilization without changing the HPT/GRPO prompt-level learning contract.

**Architecture:** The current path already runs repeated rollout rows as per-trajectory async tasks inside `AgentLoopWorker`, but the rollouter only observes completion at the prompt-group boundary after `asyncio.gather(*tasks)`. The improvement keeps `rollout.n=6`, `HptRolloutGate`, `MessageQueue`, `HptBatchAssembler`, and trainer contracts prompt-level, while moving the rollouter-internal scheduling and slot-release boundary to individual trajectory attempts through a prompt-group accumulator.

**Tech Stack:** Python, Ray actors, asyncio, veRL `DataProto`, WebOSGym agent loop, HPT `HptRolloutGate`, fully async `MessageQueue`.

## Implemented V1 Scope

The first implementation keeps the change intentionally small:

```text
async_hpt.trajectory_scheduler.enabled = true
  -> HPT-only scheduler path
  -> one-row trajectory attempts are submitted independently
  -> prompt-level payload is reconstructed only after rollout.n valid attempts return
```

The runtime derives trajectory-attempt capacity from the existing prompt-group cap:

```text
max_concurrent_trajectory_attempts =
  async_training.max_inflight_prompt_groups * actor_rollout_ref.rollout.n
```

For the current 12/6 profile this means:

```text
12 prompt groups * 6 attempts = 72 active trajectory attempts
```

Completed storage remains bounded by the existing completed prompt-group cap, but the scheduler counts both queued full groups and stranded completed attempts:

```text
completed_attempt_storage =
  MessageQueue.queue_size * rollout.n
  + accumulator.stranded_completed_attempts
```

For the current 24/6 profile this caps completed attempt storage at:

```text
24 prompt groups * 6 attempts = 144 completed attempts
```

V1 does not add wall-clock TTL, retry/top-up, policy-version drop, or trainer-facing shape changes. Those are deliberately deferred until the scheduling-only effect is measured.

---

## Partial Rollout Recovery Extension

The next implementation step keeps the V1 scheduler contract and only enables
sample-level recovery for sync-induced generation aborts:

```text
async_hpt.trajectory_scheduler.enabled = true
async_training.partial_rollout = true
async_hpt.k_max = null
```

This is not a new HPT routing mode. The HPT learner boundary remains prompt
level:

```text
trajectory attempts
  -> HptPromptGroupAccumulator
  -> prompt-level RolloutSample
  -> HptRolloutGate
  -> MessageQueue
  -> HptBatchAssembler
  -> Trainer
```

The recovery rule is final-output based:

```text
intermediate abort + final stop:
  recovered attempt
  allowed into accumulator

final abort:
  infra abort
  failed attempt
  drop the whole prompt group before HPT gate / queue put
```

RL old logprobs must still come from rollout-time logprobs. For partial rollout,
that means concatenating each generated chunk's token-level logprobs in response
order:

```text
chunk 1 token_ids/log_probs
+ chunk 2 token_ids/log_probs
+ ...
= final response_ids / rollout_log_probs
```

Do not recompute the full response old logprob from the latest policy. The
latest/current policy logprob is computed later by the learner as the numerator
side of the policy ratio; it is not the rollout old-policy anchor.

The extension intentionally keeps staleness permissive for the first experiment:

```text
async_hpt.k_max remains unset
min_global_steps / max_global_steps are preserved for observation
no partial span drop is added in this step
```

Safety is enforced through fail-closed data integrity checks rather than a new
staleness policy:

```text
calculate_log_probs=true and generated tokens have no log_probs:
  raise immediately

len(token_ids) != len(log_probs) for a generated chunk:
  raise immediately

response_mask / rollout_log_probs mismatch later in HPT assembly:
  raise immediately via existing checks

two consecutive abort chunks with no generated tokens:
  stop resuming and return the final abort
  let the existing WebOSGym infra_abort -> HPT group drop path handle it
```

Implementation status:

```text
config validation:
  trajectory scheduler + partial rollout combination is allowed

FullyAsyncLLMServerManager.generate:
  concatenates token_ids/log_probs across resumed chunks
  records partial_rollout_resume_count
  preserves min_global_steps / max_global_steps
  fails closed on chunk-level logprob corruption
  avoids infinite no-progress abort resume loops

WebOSGym agent loop:
  recovered final stop is not marked infra_abort
  final abort remains infra_abort
  partial_rollout_resume_count is preserved in agent extra_fields and diagnostics

Deferred materializer:
  recovered response_logprobs materialize into rollout_log_probs
  min/max global steps and partial recovery metadata remain in non_tensor_batch

launcher:
  async_training.partial_rollout=true in the HPT launcher
```

Focused verification:

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_partial_rollout_resume.py \
  tests/experimental/fully_async_policy/test_async_hpt_config.py::test_validate_async_hpt_config_accepts_trajectory_scheduler_with_partial_rollout \
  -q

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/agent_loop/test_web_tool_agent_loop_on_cpu.py::test_generation_preserves_recovered_partial_rollout_without_infra_abort \
  tests/experimental/agent_loop/test_web_tool_agent_loop_on_cpu.py::test_generation_marks_sglang_abort_as_infra_abort_for_rollouter_drop \
  -q

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_hpt_trajectory_scheduler_on_cpu.py \
  tests/experimental/fully_async_policy/test_async_hpt_integration.py \
  -q

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_async_hpt_config.py \
  tests/experimental/fully_async_policy/test_async_hpt_assembler.py \
  tests/experimental/fully_async_policy/test_async_hpt_training.py \
  -q

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_detach_utils_on_cpu.py \
  tests/experimental/fully_async_policy/test_async_hpt_real_processor_materialization.py \
  -q
```

Observed status:

```text
partial rollout focused tests: passed
partial rollout edge cases: passed
WebOSGym recovered/final abort tests: passed
deferred materializer rollout_log_probs test: passed
HPT trajectory scheduler + integration tests: passed
HPT config / assembler / training tests: passed
detach utils / real processor materialization tests: passed
combined HPT/WebTool regression suite: 94 passed
CUDA old-logprob anchor smoke on NVIDIA B200: passed
```

---

## Current Contract

The current HPT rollout path is:

```text
dataset prompt row
  -> prepare_single_generation_data()
     repeats the row rollout.n times
  -> AgentLoopWorker._collect_raw_outputs()
     starts one asyncio task per repeated row / trajectory
  -> asyncio.gather(*tasks)
     waits until all rollout.n trajectories finish
  -> FullyAsyncRollouter._process_single_sample_streaming()
     receives one generated prompt group
  -> HptRolloutGate
     requires exactly rollout.n scores
  -> MessageQueue.put_sample()
     sends one prompt-level RolloutSample to trainer
  -> HptBatchAssembler
     materializes one prompt-level routed sample
```

The actual unit split is:

```text
execution unit inside AgentLoopWorker:
  individual trajectory row

rollouter active slot unit:
  prompt group / RolloutSample

HPT routing unit:
  prompt group with rollout.n scores

MessageQueue / trainer unit:
  prompt-level RolloutSample
```

Important correction: the next target is not "make trajectory execution async." Trajectory execution is already async inside the group. The remaining problem is that completed trajectories are not visible to the rollouter scheduler until the entire prompt group returns from `asyncio.gather()`.

## Why Utilization Stalls

A prompt group with `rollout.n=6` behaves like this:

```text
prompt A
  A-0 done
  A-1 done
  A-2 done
  A-3 done
  A-4 done
  A-5 still running or stuck
```

Even though five trajectory attempts are done, the group still occupies one rollouter active slot. The rollouter cannot recycle those five completed attempts into new work because `_process_single_sample_streaming()` is still waiting for `generate_sequences_single(source_batch)` to return the whole group.

This produces the observed pattern:

```text
rollouter active_tasks_size is full
completed MessageQueue is empty or nearly empty
trainer waits for prompt-level samples
rollout GPUs receive sparse generation bursts
some active slots are actually waiting on WebOSGym action, screenshot, retry, reward, or a hung post-turn state
```

The recent `max_inflight_prompt_groups` / `max_completed_prompt_groups` change separated prompt-group inflight capacity from completed backlog capacity. That was useful, but it did not make partial group completion visible to the scheduler.

## Design Decision

Keep the prompt-level HPT/GRPO contract:

```text
rollout.n = 6 remains the group size
HptRolloutGate still requires rollout.n scores
MessageQueue still carries prompt-level RolloutSample objects
HptBatchAssembler and trainer still consume prompt-level samples
```

Change only the rollouter-internal scheduling boundary:

```text
submit trajectory attempts independently
release trajectory inflight slots as soon as each valid attempt returns
store valid returned attempts in a prompt_uid/group_uid accumulator
call HptRolloutGate only when accumulator has rollout.n completed attempts
put the same prompt-level RolloutSample shape into MessageQueue
```

The group is not removed from the learning objective. The group moves from the runtime scheduling boundary into an accumulator boundary.

## Explicit Non-Goals

- Do not enable or recommend `web_osgym_window_enable=True`; the existing WebOSGym windowing path is known-bad for this training profile.
- Do not push partial groups to `MessageQueue`.
- Do not change HPT/GRPO to train on fewer than `rollout.n` attempts.
- Do not retry, resume, or top-up dropped groups in v1.
- Do not convert this into a regular fully async RL behavior until the HPT-only path is stable.

## Implementation Boundaries

Add the new behavior behind an explicit HPT-only gate first, for example:

```yaml
async_hpt:
  trajectory_scheduler:
    enabled: true
```

Regular fully async RL should keep the current prompt-group path. This avoids changing non-HPT training semantics while the scheduler refactor is being proven.

If any trajectory attempt has infra abort, WebOSGym infra failure, or missing reward, mark the prompt group failed and drop it before HPT gate / queue put. This preserves the existing HPT decision:

```text
broken group:
  not SFT
  not RL
  not retried in v1
  dropped before trainer queue
```

Do not introduce a new policy-version drop rule in v1. The accumulated group should preserve existing per-row metadata such as `min_global_steps` and `max_global_steps`, but the scheduler should not interpret those fields or drop groups based on version span.

## Existing Staleness Controls

The current code uses "staleness" for several different controls. Keep these meanings separate.

### 1. Completed Backlog / Queue Pressure

`FullyAsyncRollouter.set_max_required_samples()` computes the historical `max_required_samples` from:

```text
required_samples * (staleness_threshold + 1) * trigger_parameter_sync_step
```

The active launcher now uses explicit prompt-group caps:

```text
async_training.max_inflight_prompt_groups = 12
async_training.max_completed_prompt_groups = 24
```

So the direct pause/drop controls are:

```text
max_inflight_prompt_groups:
  maximum started prompt groups in the legacy path

max_completed_prompt_groups:
  maximum completed prompt groups allowed to wait for trainer consumption
```

`_should_pause_generation()` pauses generation when either the message queue is full or `completed_samples >= max_completed_samples`.

### 2. Completed Slot Reservation

The current rollouter reserves completed budget only after a prompt group has fully returned from generation and before HPT gate / queue put:

```text
generated prompt group returned
  -> _reserve_completed_sample_slot()
  -> HptRolloutGate
  -> MessageQueue.put_sample()
```

If completed budget is full, the prompt group is dropped before HPT gate and queue put. This is an over-budget completed-group drop, not a trajectory-level drop.

### 3. Parameter Sync Reset

After `trigger_parameter_sync_step` learner steps, trainer increments `current_param_version`, updates rollout weights, and calls `rollouter.reset_staleness()`.

Current reset behavior:

```text
queue_size = MessageQueue.get_queue_size()
completed_samples = queue_size
staleness_samples = completed_samples
```

Important correction: active tasks are not counted as completed/stale backlog after the recent cap split. This prevents in-flight groups from consuming completed budget just because they are running.

### 4. HPT Policy-Version Staleness

HPT has a separate branch-aware filter:

```text
async_hpt.k_max
```

If set, `filter_hpt_stale_rollout_samples()` drops RL prompt groups where:

```text
current_param_version - max(group max_global_steps) > k_max
```

SFT routes are exempt because tau* supervision is fixed offline data. The current launcher does not set `async_hpt.k_max`, so this hard filter is currently inactive unless explicitly enabled.

The trainer still records monitoring metrics from:

```text
min_global_steps
max_global_steps
trajectory_param_versions
fully_async/partial/max_partial_span
fully_async/count/stale_trajectory_processed
```

These are currently observability fields unless `async_hpt.k_max` is enabled. The trajectory scheduler v1 must not enable `async_hpt.k_max` or add a replacement hard filter.

## Accumulator-Compatible Staleness Design

The accumulator must not accidentally turn partial trajectory completion into trainer-visible completed samples.

### Budget Accounting

Use separate counters:

```text
active_trajectory_attempts:
  individual running attempts
  consumes trajectory scheduler capacity
  does not consume completed prompt-group budget

open_prompt_groups:
  prompt groups with at least one started or completed attempt
  used for observability and optional wall-clock TTL
  does not consume completed prompt-group budget

stranded_completed_attempts:
  completed attempts waiting for slow siblings
  does not consume completed prompt-group budget

completed prompt groups:
  groups with exactly rollout.n valid returned attempts
  consumes completed prompt-group budget before HPT gate / queue put
```

Do not increment `completed_samples` for individual completed attempts. Increment it only when the accumulator produces a full prompt group.

### Capacity Defaults

Keep `max_completed_prompt_groups` as prompt-group backlog capacity.

For the new scheduler, derive a trajectory-attempt cap from the existing prompt-group cap unless explicitly configured:

```text
max_inflight_trajectory_attempts =
  max_inflight_prompt_groups * rollout.n
```

For the current 12/6 profile:

```text
12 prompt groups * 6 attempts = 72 active trajectory attempts
```

This preserves the nominal concurrency budget while making slot release real at the trajectory-attempt level.

### Metadata Semantics

Each attempt payload may carry `min_global_steps` and `max_global_steps` through the generation path. A completed accumulator group must preserve those per-row values when reconstructing the prompt-level payload.

v1 does not calculate version span, does not enable `async_hpt.k_max`, and does not add a new policy-version drop rule. This keeps the first scheduler change focused on slot reuse and avoids mixing utilization effects with a new data freshness policy.

### Wall-Clock Staleness

Wall-clock TTL is not part of v1. The current implementation only drops a scheduler group when an attempt explicitly returns one of the existing infrastructure failure signals:

```text
read timeout
Web/OSGym retryable/upstream failure
infra_abort marker
```

If long-lived partial groups remain a live bottleneck after v1 measurement, add TTL as a separate feature with tests and metrics. Do not mix that policy change into the first scheduler rollout.

### Parameter Sync / Abort Semantics

If parameter sync aborts active generation and an attempt receives `infra_abort=True`, mark its prompt group failed. Do not mix aborted attempts with completed siblings.

```text
any infra-aborted attempt in group
  -> group failed
  -> drop before HPT gate / queue put
```

This preserves the current group-level HPT decision while allowing the scheduler to release unrelated trajectory slots promptly.

## Rollout Phase Trace Plan

The next debugging step is not another scheduling change. First add a
feature-gated trace that separates rollout wall time into measurable phases.
This must follow `WebOSWorld/AGENTS.md`:

```text
keep HPT/trainer contracts unchanged
keep the existing WebOSGym windowing path disabled
avoid launcher-only diagnosis when code boundaries need instrumentation
avoid broad best-effort logging in training-critical data paths
do not log images, prompts, credentials, or large payloads
```

### Trace Goal

The trace must answer two questions independently:

```text
1. Is GPU idle caused by time outside SGLang?
   examples: WebOSGym HTTP, screenshot decode, prompt rebuild, trace PNG/JSON write,
   Ray/queue/scheduler waiting.

2. If time is inside SGLang, which internal multimodal phase dominates?
   examples: image preprocessing, vision encoder, language-model prefill/decode.
```

Do not assume that "many screenshots" means only image preprocessing is slow.
For VLM requests, image count can increase CPU preprocessing, vision encoder
work, and effective prefill context together.

### Canonical Switch

Use one canonical environment variable:

```bash
VERL_ROLLOUT_TRACE=0  # off
VERL_ROLLOUT_TRACE=1  # veRL/WebOSWorld boundary trace
VERL_ROLLOUT_TRACE=2  # include SGLang-internal multimodal trace when available
```

When `VERL_ROLLOUT_TRACE=1` is enabled from the HPT launcher, the launcher now
starts a lightweight GPU-utilization sampler for the rollout GPUs. Phase
trace without GPU samples shows where wall time is spent, but it does not prove
whether the GPU was actually idle during that interval. GPU samples without phase
trace show idle windows, but not what each rollouter was doing. The two logs must
share the same run timestamp / rollout data directory so they can be joined.

Keep this automation in the bash launcher, not inside trainer or rollouter
Python logic. The Python trace path should stay focused on structured phase
events and should not own background `nvidia-smi` processes.

Level 1.5 uses one explicit opt-in in addition to Level 1:

```bash
VERL_ROLLOUT_TRACE=1
VERL_ROLLOUT_TRACE_QWENVL_DEBUG=1
```

This raises SGLang `log_level` to `debug` for a short diagnostic run so existing
`[QwenVLProcessor Perf]` lines can be joined with veRL rollout trace events. Do
not enable it for long training runs by default.

`VERL_ASYNC_SKD_TRACE` should not be the public switch for this HPT path. It is
SKD-named and misleading for WebOSGym HPT. Do not blindly rename SKD-specific
files under `verl/experimental/async_skd/`, `verl/experimental/skd_agent_loop.py`,
or `verl/experimental/teacher_loop/`. For shared code currently used by this
path, prefer `VERL_ROLLOUT_TRACE` and only keep old aliases as transitional
compatibility where necessary.

`WEB_OSGYM_UNIT_TRACE` should not remain a separate phase-trace switch. Its
current purpose is final trajectory/unit summary. Fold that summary under
`VERL_ROLLOUT_TRACE=1` or leave it as a backward-compatible alias with a clear
deprecation note.

Implementation note: this patch does not change `WEB_OSGYM_UNIT_TRACE`. It is a
final unit-summary switch, not a phase-timing switch, so it is left as a
backward-compatible cleanup item rather than mixed into the Level 1/1.5 patch.

### Trace Levels

Level 1 is the default diagnostic layer. It should distinguish SGLang-internal
time from all external rollout work without modifying the trainer or HPT data
contracts.

```text
web_tool.start_http_begin / web_tool.start_http_done:
  WebOSGym session start latency

web_tool.image_decode_done with operation=start:
  initial screenshot decode latency and dimensions

web_agent.generation_input_build_done:
  server prompt ids/messages/images prepared for generation

web_agent.generate_begin / web_agent.generate_done:
  agent-loop boundary around server_manager.generate(...)

llm_manager.remote_generate_begin:
  request is about to await a remote SGLang server

sglang.generate_request_done:
  SGLang request returned to the veRL wrapper, including existing meta_info

llm_manager.remote_generate_done:
  remote generate await completed, including total elapsed time

web_tool.action_http_begin / web_tool.action_http_done:
  WebOSGym gateway HTTP action request latency

web_tool.image_decode_done:
  base64 screenshot decode to PIL/RGB latency and image dimensions
```

Deferred Level 1 points:

```text
web_agent.observation_commit_done:
  not implemented yet; useful if generation and tool timings still do not
  explain idle gaps

web_agent.trace_write_done:
  not implemented yet; useful if rollout artifact PNG/JSONL writing is suspected

rollouter.statistics:
  not implemented yet in this patch; use existing rollouter logs/statistics first
```

Level 2 is only needed after Level 1 shows that `remote_generate_ms` dominates.
It should expose SGLang internal multimodal phases. Current SGLang output meta
already includes fields such as:

```text
queue_time
prefill_waiting_latency
prefill_launch_latency
inference_time
e2e_latency
decode_throughput
```

These fields are useful, but they are not a complete split of:

```text
image preprocessing
vision encoder
language-model prefill/decode
```

To fully split those phases, SGLang-internal instrumentation is required.
Relevant hook points observed in the installed SGLang package are:

```text
tokenizer_manager._tokenize_one_request:
  calls mm_processor.process_mm_data_async(...)

qwen_vl.QwenVLImageProcessor.process_mm_data_async:
  already measures load_time, preprocess_time, process_time,
  get_rope_index_time, total_time via debug logging

mm_utils.general_mm_embed_routine:
  calls embed_mm_inputs(...) before language_model(...)

qwen3_vl.Qwen3VLForConditionalGeneration.get_image_feature:
  calls self.visual(pixel_values, grid_thw=...) for the vision encoder

model_runner / scheduler request time stats:
  already expose prefill/decode scheduler timings, but not a clean
  image-preprocess vs vision-encoder split
```

Therefore the correct implementation is two-layered:

```text
VERL_ROLLOUT_TRACE=1:
  WebOSWorld/veRL trace only.
  Enough to decide whether the bottleneck is outside SGLang or inside SGLang.

SGLang QwenVLProcessor debug log:
  Short diagnostic run only.
  Uses existing [QwenVLProcessor Perf] lines and joins them with veRL request
  ids before adding a formal SGLang patch.

VERL_ROLLOUT_TRACE=2:
  Adds SGLang-internal trace if we carry a local SGLang patch or upstreamable
  SGLang instrumentation.
  Required for exact image preprocessing vs vision encoder vs prefill split.
```

Do not patch installed SGLang site-packages casually as part of HPT code cleanup.
If Level 2 is needed, treat it as a separate, feature-gated SGLang diagnostic
patch with its own tests or controlled smoke run.

### Level 1.5: Existing QwenVLProcessor Debug Log

Before implementing `VERL_ROLLOUT_TRACE=2`, use the existing Qwen VL processor
debug log in a short diagnostic run. The installed SGLang Qwen VL processor
already emits:

```text
[QwenVLProcessor Perf] rid=..., load_time=..., preprocess_time=...,
process_time=..., get_rope_index_time=..., total_time=...
```

The veRL SGLang wrapper already passes the SGLang request id as:

```python
"rid": request_id
```

and `AsyncLLMServerManager.generate()` records:

```text
rollout_request_id
rollout_request_instance_id
rollout_server_id
rollout_remote_generate_ms
rollout_image_count
```

So the diagnostic join key is:

```text
veRL rollout_request_instance_id
  == SGLang rid
  == [QwenVLProcessor Perf] rid
```

Use this only as an intermediate diagnostic layer:

```text
Level 1:
  Is the bottleneck outside SGLang or inside remote_generate?

Level 1.5:
  If inside remote_generate, how much of that is Qwen VL processor time?

Level 2:
  If Qwen processor time is insufficient to explain the latency, add SGLang
  internal instrumentation for vision encoder and prefill.
```

The Level 1.5 run should be short because it requires SGLang debug logging:

```text
SGLang log_level=debug
grep/parse only [QwenVLProcessor Perf]
join by rid with VERL_ROLLOUT_TRACE=1 events
```

Do not turn global SGLang debug logging into the default long-run setup. It is
noisy, can perturb runtime behavior, and does not expose the vision encoder
time. Its purpose is to avoid adding a SGLang patch before we know whether image
processor time is large enough to matter.

### Event Shape

Use compact structured events. The log line should be grep-able and parseable,
but should not include large payloads:

```json
{
  "event": "rollout_phase",
  "ts": 1782451200.123,
  "mono_ns": 123456789000,
  "pid": 12345,
  "stage": "web_tool.action_http_done",
  "elapsed_ms": 812.4,
  "request_id": "optional",
  "request_instance_id": "optional",
  "tool_request_id": "optional",
  "task_id": "spreadsheet_x",
  "prompt_uid": "optional",
  "rollout_index": 3,
  "image_count": 18,
  "image_width": 1920,
  "image_height": 1080,
  "prompt_tokens": 2310,
  "server_id": 2
}
```

For worker-level diagnosis, the important join keys are:

```text
pid:
  process-level worker identity

request_id:
  one WebOSGym trajectory / agent loop flow

request_instance_id:
  one model generation call; this should match SGLang rid for Level 1.5 joins

server_id:
  SGLang replica / rollout server selected for the generation request

tool_request_id:
  SurfGym/WebOSGym gateway request identity

task_id:
  environment task identity
```

These fields are what let us distinguish:

```text
worker A is waiting in remote_generate
worker B is in WebOSGym action HTTP
worker C is rebuilding a prompt with many images
worker D has no recent event and may be hung between traced boundaries
```

Event trace is still event-based. If a worker is silent for a long interval, the
absence of events must be interpreted together with the last event for the same
`request_id` / `pid` and the simultaneous GPU-utilization samples. If this is
not enough, add a later low-frequency rollouter summary; do not mix that policy
change into the first trace run.

Allowed fields are scalar strings, numbers, booleans, or small lists of scalar
values. Do not log:

```text
base64 image data
raw prompt text
raw model response text
Basic Auth credentials
API keys or tokens
large token arrays
```

### Implemented Level 1/1.5 Scope

Task A: Add a small trace helper. Implemented.

```text
Create: verl/utils/rollout_phase_trace.py
Responsibility: one env parser and one structured event emitter.
```

The helper is intentionally tiny:

```text
rollout_trace_level()
get_rollout_trace_level()
rollout_trace_enabled(level=1)
is_rollout_trace_enabled(level=1)
should_enable_qwenvl_processor_debug()
trace_rollout_phase(stage, level=1, **fields)
```

It writes to the existing process stdout path as one compact JSON
event per call. Do not introduce a new queue, Ray actor, background writer, or
metrics system for the first implementation.

Task B: Add boundary trace points in the active path. Implemented.

```text
verl/tools/web_osgym_tool.py:
  web_tool.start_http_begin / web_tool.start_http_done
  web_tool.action_http_begin / web_tool.action_http_done / error
  web_tool.image_decode_done with operation=start/action
  web_tool.action_complete

verl/experimental/agent_loop/web_tool_agent_loop.py:
  web_agent.generation_input_build_done
  web_agent.generate_begin / web_agent.generate_done

verl/experimental/agent_loop/agent_loop.py:
  llm_manager.remote_generate_begin / done / error
  request_instance_id is preserved as the join key

verl/workers/rollout/sglang_rollout/async_sglang_server.py:
  sglang.launch_server_args
  sglang.generate_entry
  sglang.generate_request_begin / done / error
  existing SGLang meta_info timing fields are emitted when present
```

Keep edits local to measurement boundaries. Do not change generation outputs,
HPT routing, `DataProto`, `RolloutSample`, `HptRolloutGate`, `MessageQueue`, or
`HptBatchAssembler`.

Task C: Defer trace artifact write timing.

The `trace_write_done` point is still important because the current launcher writes
WebOSGym trace artifacts under `WEB_OSGYM_TOOL_TRACE_DIR="${ROLLOUT_DATA_DIR}"`.
PNG encoding and JSONL writes can be CPU/disk bottlenecks and should be measured
before assuming all non-GPU time is environment interaction. It was not included
in the first patch to keep Level 1 focused on generation and environment
interaction boundaries.

Task D: Add the Level 1.5 diagnostic path before any SGLang patch. Implemented.

```text
Confirm veRL trace events include rollout_request_instance_id.
Set VERL_ROLLOUT_TRACE_QWENVL_DEBUG=1 for a short diagnostic.
Parse [QwenVLProcessor Perf] lines.
Join by rid == rollout_request_instance_id.
Compare qwen_vl_processor_total_ms against rollout_remote_generate_ms.
```

This does not require modifying SGLang internals. It should be documented as a
diagnostic procedure, not as a stable training configuration.

Task E: Add Level 2 plan but do not mix it into the first HPT patch. Deferred.

```text
SGLang image preprocessing:
  process_mm_data_async timing from the Qwen VL processor path

SGLang vision encoder:
  get_image_feature / self.visual(...) timing

SGLang prefill/decode:
  existing scheduler/model_runner request time stats plus any missing split
  added in a SGLang-side patch
```

Level 2 should propagate scalar timings into SGLang `meta_info` if possible, so
the veRL wrapper can log them from `sglang.generate_request_done`. If that is not
possible without invasive SGLang changes, keep Level 2 as a local diagnostic
patch and do not represent it as a stable WebOSWorld contract.

### Tests

Tests intentionally focus on real rollout boundaries rather than helper
existence checks:

```text
tests/utils/test_rollout_phase_trace_on_cpu.py:
  AsyncLLMServerManager.generate() uses a fake load balancer and fake remote
  server, verifies that request_instance_id is the remote request id and the
  trace join key

tests/experimental/agent_loop/test_web_tool_agent_loop_on_cpu.py:
  _handle_generating_state() runs the actual prompt-build/generate output path
  and verifies generation_input_build/generate trace values

tests/experimental/agent_loop/test_web_osgym_tool_on_cpu.py:
  WebOsGymTool.create() and execute() run the actual start/action response path
  and verify HTTP/image-decode trace values
```

Do not require GPU for Level 1 tests. GPU is useful only for an optional
diagnostic smoke after the trace is in place.

Focused verification:

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/agent_loop/test_web_osgym_tool_on_cpu.py \
  tests/experimental/agent_loop/test_web_tool_agent_loop_on_cpu.py \
  tests/utils/test_rollout_phase_trace_on_cpu.py \
  -q

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m py_compile \
  verl/utils/rollout_phase_trace.py \
  verl/experimental/agent_loop/agent_loop.py \
  verl/experimental/agent_loop/web_tool_agent_loop.py \
  verl/tools/web_osgym_tool.py \
  verl/workers/rollout/sglang_rollout/async_sglang_server.py

/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_partial_rollout_resume.py \
  -q
```

Observed verification:

```text
rollout phase trace + WebOSGym agent/tool tests: 98 passed
py_compile touched trace files: passed
partial rollout regression tests: 10 passed
```

### Runbook For Measurement

Precheck before starting a trace run:

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits
ps -eo pid,ppid,etimes,pcpu,pmem,args | rg 'sglang|fully_async|ray|VLMEval'
```

Do not start an HPT trace run while another SGLang/VLMEval server is using the
rollout GPUs. External SGLang load makes GPU all-zero / active windows
uninterpretable for HPT root-cause analysis.

Current local launcher mitigation:

```text
actor_rollout_ref.rollout.multi_turn.max_assistant_response_tokens = 4096
```

This is intentionally the only throughput-shaping change in the current
launcher profile. Keep the total response budget and turn caps unchanged for
this run:

```text
data.max_response_length = 51200
max_user_turns = 36
max_assistant_turns = 36
```

Rationale:

```text
Lowering data.max_response_length would affect too many trajectories because
the latest partial run already has response_end_total near 49k at p50.

Lowering max_user_turns / max_assistant_turns would shorten exploration horizon.

Lowering only max_assistant_response_tokens from 8192 to 4096 targets the
single-assistant-turn runaway tail while preserving the episode-level budget.
```

For the next expensive run, use:

```bash
nohup bash WebOSWorld/run_qwen35_webgym_fully_async_hpt_tool_veomni.sh \
  > logs/nohup/hpt_rollout_trace_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

The launcher contains the trace switches for this diagnostic profile:

```bash
VERL_ROLLOUT_TRACE=1
VERL_ROLLOUT_TRACE_QWENVL_DEBUG=1
```

With `VERL_ROLLOUT_TRACE=1`, the launcher writes a 1-second GPU util
log for the rollout GPUs under the same run timestamp. This keeps the terminal
command simple and prevents a mismatch between the nohup log, rollout trace
artifacts, and GPU-utilization samples.

The 2026-06-26 gateway stress check narrowed the first trace target:

```text
WebOSGym action/observe is unlikely to explain 20s-77s all-zero windows:
  actual WebOsGymTool single-session action ~= 1.24s
  actual WebOsGymTool 32-way action p50 ~= 1.96s
  actual WebOsGymTool 32-way action p90 ~= 2.09s
  actual WebOsGymTool 32-way action max ~= 2.45s
  actual WebOsGymTool 72-way start/action/reward all succeeded
  actual WebOsGymTool 72-way total p90 ~= 9.20s
  actual WebOsGymTool 72-way total max ~= 15.28s
  actual WebOsGymTool 72-way action p90 ~= 2.44s
  actual WebOsGymTool 72-way action max ~= 2.88s

72-way start/allocate can still become the largest WebOSGym-side component:
  latest stress start p90 ~= 7.86s
  latest stress start max ~= 13.95s
  this remains a max_inflight risk,
  but it is still too short to explain the 20s-77s all-zero windows by itself.
```

Therefore the next trace run should primarily split:

```text
remote_generate await time
vs
SGLang queue/prefill/inference/admission/pause time
```

Use the idle-window join helper after any short trace run:

```bash
python -m WebOSWorld.diagnostics.analyze_hpt_idle_windows \
  --log logs/nohup/<trace-run>.log \
  --gpu-log logs/nohup/<trace-run-gpu1s>.log \
  --gpus 4,5,6,7 \
  --min-idle-seconds 20
```

Also summarize the corresponding rollout dump:

```bash
python -m WebOSWorld.diagnostics.summarize_rollout_dump \
  logs/rollout_data/<trace-run-rollout-data-dir>
```

For a useful diagnostic run, `remote_generate_ms.count` must be nonzero. The
older `hpt_pr451_resume_gs25_partial_20260626_033453` dump had
`remote_generate_ms.count=0` and `null=19546`, so it could show image and
response-length long tails but not the actual remote generation wait time.

Also summarize trajectory-attempt groups from `summary.json`:

```bash
python -m WebOSWorld.diagnostics.summarize_hpt_trajectory_groups \
  logs/rollout_data/<trace-run-rollout-data-dir>
```

Also summarize trainer metric lines from the corresponding nohup log:

```bash
python -m WebOSWorld.diagnostics.summarize_hpt_trainer_metrics \
  logs/nohup/<hpt-run>.log
```

Also summarize the direct trainer collection waits:

```bash
python -m WebOSWorld.diagnostics.summarize_hpt_collection_waits \
  logs/nohup/<hpt-run>.log
```

This is needed because the scheduler/partial-rollout changes can improve drop
loss while still making each surviving attempt longer. In the current evidence:

```text
previous scheduler run:
  num_turns p50 = 22
  group_max_turns p50 = 36
  tool_budget_exhausted_groups = 234 / 476

latest partial run:
  num_turns p50 = 34
  group_max_turns p50 = 40
  tool_budget_exhausted_groups = 163 / 220
```

So the next run must be judged by both:

```text
GPU request supply / remote_generate timing
trajectory lifetime and tool_response_budget_exhausted rate
trainer idle ratio / mq_queue_size / stranded_completed_attempts
```

The latest non-trace partial run produced:

```text
rollout_trace_events = 0
>=20s all-zero windows = 53
windows_with_no_legacy_events = 24
```

This means the current logs can narrow the candidate set but cannot prove
whether the remaining idle time is inside `remote_generate` or inside SGLang.

The 2026-06-26 realistic separation checks narrowed the candidate set further:

```text
WebOSGym 72-way start/action/reward probe:
  success = 72 / 72
  wall_ms ~= 8661.5
  action_ms p90 ~= 743.4
  action_ms max ~= 875.0
  total_ms p90 ~= 7878.9
  total_ms max ~= 8509.9

Qwen/Qwen3.5-9B processor prompt-build probe:
  image_count=22
  p90 ~= 957.3 ms
  max ~= 970.3 ms

SGLang standalone log probe:
  prefill queue_req_nonzero = 0
  decode queue_req_nonzero = 0
  prefill estimated_ms p90 ~= 13276.6
  prefill estimated_ms p99 ~= 20432.6
  QwenVLProcessor total_ms p90 ~= 1263.5
```

Therefore do not spend the next iteration on WebOSGym action/observe or
agent-side prompt-build optimization. The next measurement must target
`remote_generate` and SGLang long-context prefill/decode behavior, plus the
trainer-facing group completion starvation.

Trainer metric correlation from the existing HPT logs also supports this:

```text
previous scheduler run:
  corr(timing_s/step, timing_s/gen) ~= 0.998

latest partial run:
  corr(timing_s/step, timing_s/gen) ~= 0.989
  active_tasks_size = 72 on every metric line
  pending_queue_size = 128 on every metric line
  mq_queue_size = 0 on every metric line
```

Interpretation:

```text
the trainer is not slow because update/backprop dominates;
it is mostly waiting for rollout collection.

the rollouter is not empty;
active trajectory slots and input queue are full.

the trainer queue is empty;
completed prompt groups are not arriving fast enough.
```

Direct collection wait lines show that partial rollout helped but did not remove
trainer starvation:

```text
previous scheduler run:
  collection wait p50 ~= 673.9s
  collection wait p90 ~= 1749.3s
  collection wait max ~= 2436.9s

latest partial run:
  collection wait p50 ~= 638.6s
  collection wait p90 ~= 1005.8s
  collection wait max ~= 2003.9s
```

This is why the result can look contradictory:

```text
partial rollout improves drop/recovery and reduces part of the wait tail,
but surviving attempts are longer and still do not produce trainable groups
fast enough to keep the trainer queue non-empty.
```

So the remaining question is not "is WebOSGym action slow?" but:

```text
why do active trajectory attempts take so long to become trainable groups?
```

The next trace run must answer this at the `remote_generate` boundary and,
if needed, inside SGLang prefill/decode.

If `remote_generate_ms` dominates and SGLang queue time is not enough to explain
it, run a short Level 1.5 diagnostic with SGLang debug logging enabled in the
SGLang launch arguments:

```text
VERL_ROLLOUT_TRACE=1
VERL_ROLLOUT_TRACE_QWENVL_DEBUG=1
```

Then extract only:

```text
[QwenVLProcessor Perf]
rollout_phase events with rollout_request_instance_id / rollout_remote_generate_ms
```

and join them by:

```text
rid == rollout_request_instance_id
```

For existing SGLang logs, use the lightweight log summary first:

```bash
python -m WebOSWorld.diagnostics.summarize_sglang_log \
  /NHNHOME/OSWorld/VLMEvalKit/logs/<sglang-log>.out
```

The current standalone step35 log shows `queue_req_nonzero=0` for both prefill
and decode while prefill estimated duration has p90 ~= 13.2s and p99 ~= 19.2s.
That weakens the SGLang admission-queue hypothesis and keeps long-context
prefill/decode execution as the stronger remaining candidate. It is still
supporting evidence only; the decisive split requires a short HPT trace run with
`VERL_ROLLOUT_TRACE=1`.

Then compare phase totals over the same time window as GPU utilization samples:

```text
if web_tool.action_http/image_decode/trace_write dominates:
  bottleneck is outside SGLang and should be fixed in WebOSGym/runtime I/O

if remote_generate dominates and SGLang meta shows high queue_time:
  request supply or SGLang scheduling/replica imbalance is suspect

if remote_generate dominates and queue_time is low:
  use Level 1.5 to estimate Qwen VL processor time

if remote_generate dominates, queue_time is low, and QwenVLProcessor total_time
is small:
  SGLang vision encoder / LM prefill / decode is likely dominant; implement
  Level 2 before tuning launch args

if prompt_build dominates:
  chat-template/image list construction or accumulated multimodal context handling
  is the issue
```

Do not use `web_osgym_window_enable=True` as a measurement shortcut or fix.

## Code Plan

### Task 1: Lock The Current Limitation In A Test

**Files:**
- Modify: `tests/experimental/fully_async_policy/test_fully_async_rollouter_on_cpu.py`

- [ ] Add a CPU test with one prompt group where `rollout.n=6`, five fake trajectory attempts finish quickly, and one fake attempt is intentionally delayed.
- [ ] Assert current prompt-group path does not call `MessageQueue.put_sample()` until the slow attempt finishes.
- [ ] Use this test as the before-state for the scheduler refactor, not as a permanent desired behavior.

Expected lesson from the test:

```text
internal trajectory tasks may finish independently
but prompt-group return waits for the slowest attempt
```

### Task 2: Add The Accumulator Types

**Files:**
- Create: `verl/experimental/fully_async_policy/hpt_rollout_accumulator.py`
- Test: `tests/experimental/fully_async_policy/test_hpt_rollout_accumulator.py`

Add an internal result type, not a trainer-facing type:

```python
@dataclass
class HptTrajectoryAttemptResult:
    prompt_uid: str
    group_uid: str
    rollout_index: int
    payload: DataProto | DeferredAgentLoopOutputs
    failed: bool = False
    failure_reason: str | None = None
```

Add an accumulator:

```python
@dataclass
class CompletedHptPromptGroup:
    prompt_uid: str
    group_uid: str
    attempt_payloads: list[DataProto | DeferredAgentLoopOutputs]


@dataclass
class FailedHptPromptGroup:
    prompt_uid: str
    group_uid: str
    failure_reason: str
    completed_attempts: int


class HptPromptGroupAccumulator:
    def __init__(self, rollout_n: int) -> None:
        self.rollout_n = rollout_n
        self._groups: dict[str, _OpenHptPromptGroup] = {}

    def add(self, result: HptTrajectoryAttemptResult) -> None:
        """Record one finished attempt or mark its group failed."""

    def pop_ready(self) -> list[CompletedHptPromptGroup]:
        """Return and remove groups with exactly rollout_n valid returned attempts."""

    def pop_failed(self) -> list[FailedHptPromptGroup]:
        """Return and remove groups that should be dropped before HPT gate."""

    def stranded_count(self) -> int:
        """Count completed attempts currently waiting for slow siblings."""
```

Required behavior:

- Reject duplicate `rollout_index` inside the same group.
- Reject mixed `prompt_uid` inside the same group.
- Mark a group failed if any attempt fails.
- Report a group ready only after exactly `rollout.n` valid returned attempts.
- Preserve row order by `rollout_index` when building the completed group.

### Task 3: Add One-Row Generation For HPT Scheduler

**Files:**
- Modify: `verl/experimental/fully_async_policy/fully_async_rollouter.py`
- Modify: `verl/experimental/fully_async_policy/detach_utils.py` if a reusable one-row split helper is needed.
- Test: `tests/experimental/fully_async_policy/test_fully_async_rollouter_on_cpu.py`

Current path:

```python
ret = await self.async_rollout_manager.generate_sequences_single(source_batch)
```

New HPT scheduler path:

```text
source prompt row
  -> repeat rollout.n as today
  -> split repeated DataProto into one-row attempt batches
  -> submit each one-row batch as an independent task
  -> accumulator stores each completed attempt
  -> completed group is reconstructed as length rollout.n payload
```

The one-row attempt still uses the existing `AgentLoopWorker` and WebOSGym loop. This plan changes scheduling, not the environment execution logic.

### Task 4: Reconstruct The Prompt-Level Payload Before HPT Gate

**Files:**
- Create or extend: `verl/experimental/fully_async_policy/hpt_rollout_accumulator.py`
- Modify: `verl/experimental/fully_async_policy/fully_async_rollouter.py`
- Test: `tests/experimental/fully_async_policy/test_hpt_rollout_accumulator.py`

For completed groups:

```text
length-1 attempt payloads
  -> concatenate in rollout_index order
  -> produce the same length-rollout.n payload shape as current generate_sequences_single(source_batch)
  -> call HptRolloutGate.route_rollout_sample
  -> put prompt-level RolloutSample into MessageQueue
```

For `DataProto`, use `DataProto.concat` after schema validation.

For `DeferredAgentLoopOutputs`, merge:

```text
raw_outputs
input_non_tensor_batch rows
validate flag
```

Do not hardcode that current non-windowed runs always return `DataProto`; keep the helper shape-safe.

### Task 5: Move Capacity Metrics To Actual Attempts

**Files:**
- Modify: `verl/experimental/fully_async_policy/fully_async_rollouter.py`
- Test: `tests/experimental/fully_async_policy/test_fully_async_rollouter_on_cpu.py`

Add metrics for the new HPT scheduler path:

```text
monitor/active_tasks_size
monitor/hpt/open_prompt_groups
monitor/hpt/stranded_completed_attempts
monitor/hpt/completed_attempt_storage
static/max_concurrent_trajectories
```

Keep existing prompt-group metrics for backward compatibility:

```text
monitor/active_tasks_size
static/max_inflight_prompt_groups
static/max_completed_prompt_groups
```

Clarify in logs that `static/max_concurrent_trajectories = max_inflight_prompt_groups * rollout.n` is nominal in the legacy path, while the new scheduler reports actual active attempts.

### Task 6: Preserve Conservative Staleness And Drop Semantics

**Files:**
- Modify: `verl/experimental/fully_async_policy/fully_async_rollouter.py`
- Test: `tests/experimental/fully_async_policy/test_fully_async_rollouter_on_cpu.py`

Rules:

```text
in-flight attempts:
  do not consume completed budget

partial accumulator groups:
  do not consume completed budget

completed full group:
  reserve completed slot
  run HptRolloutGate
  put prompt-level RolloutSample into MessageQueue

infra-failed group:
  drop before HPT gate
  do not queue
  do not retry or top-up in v1

parameter-sync abort:
  mark affected attempts/groups failed
  preserve existing "abort means infra drop" policy
```

The existing `HptBatchAssembler`, `filter_hpt_stale_rollout_samples`, and trainer behavior should remain unchanged. If those tests need modification, that is a warning that the scheduler refactor leaked across the intended boundary.

### Task 7: Verification

**Files:**
- Test: `tests/experimental/fully_async_policy/test_hpt_rollout_accumulator.py`
- Test: `tests/experimental/fully_async_policy/test_fully_async_rollouter_on_cpu.py`
- Existing HPT tests under `tests/experimental/fully_async_policy/`

Run CPU tests first:

```bash
cd /NHNHOME/OSWorld
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest \
  tests/experimental/fully_async_policy/test_hpt_rollout_accumulator.py \
  tests/experimental/fully_async_policy/test_fully_async_rollouter_on_cpu.py \
  tests/experimental/fully_async_policy/test_async_hpt_assembler.py \
  -q
```

Expected:

```text
all selected tests pass
```

Then run a tiny live HPT check and compare:

```text
completed prompt groups per minute
stranded completed attempts
active trajectory attempts
Loop collection completed wait time
rollout GPU burst density
infra-aborted groups
HPT SFT/RL route counts
```

## Final Contract

The scheduler refactor is acceptable only if this remains true:

```text
HPT/GRPO/trainer still see prompt groups.
Only the rollouter-internal completion boundary moves from prompt group to trajectory attempt.
```

If implementing the scheduler requires changing `HptBatchAssembler`, actor loss, trainer queue semantics, or HPT route metadata shape, stop and re-evaluate the design.
