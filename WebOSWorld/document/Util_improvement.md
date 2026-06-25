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
