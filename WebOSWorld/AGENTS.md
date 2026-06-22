# WebOSWorld Agent Notes

> Scope: these notes apply to work under `WebOSWorld/`.
> They supplement the repository root `AGENTS.md`; they do not replace the
> verl contribution, testing, PR, or accountability rules.

## Project Goal

WebOSWorld is integrating Hybrid Post-Training (HPT) into the existing fully
async RL path without creating a separate SFT trainer or a parallel training
engine. The intended shape is a thin HPT layer around the current async flow:

```text
Rollouter -> HptRolloutGate -> Queue -> HptBatchAssembler -> Trainer
```

When HPT is disabled, the existing fully async RL path must remain intact.

## Read First

Use these files as the map for HPT work. Do not copy their detailed equations or
implementation notes into this file.

- `reference/Towards a Unified View of Large Language Model Post-Training.pdf`
  explains the paper-level HPT and unified post-training idea.
- `reference/async_hpt_implementation_spec (1).md` adapts HPT to async RL,
  staleness, multimodal `tau*`, and prompt-level routing.
- `document/Plan.md` is the current implementation plan grounded in the veRL
  codebase and should be the main planning reference.
- `document/qwen35_checkpoint_merge_sglang.md` records the operational FSDP
  merge, validation, and SGLang launch procedure for Qwen3.5 checkpoints.
- `run_qwen35_webgym_fully_async_rl_tool_veomni.sh` is the plain fully async RL
  launcher baseline.
- `run_qwen35_webgym_fully_async_hpt_tool_veomni.sh` is the HPT v1 launcher
  contract draft. It is not the source of truth for code contracts.

Implementation decisions should prioritize:

```text
1. Actual veRL code contracts
2. WebOSWorld/document/Plan.md
3. WebOSWorld/reference/async_hpt_implementation_spec (1).md
4. The HPT paper PDF
5. Launcher scripts
```

## Environment

Use the existing conda environment for WebOSWorld verification:

```bash
conda run -n skd-cudnn <command>
```

The environment lives at `/home/sogang_nlpy/miniconda3/envs/skd-cudnn` and is
read-only for agent work. Do not install, remove, or upgrade packages there. If
`conda` is not available in the current shell, use the environment's Python
binary directly:

```bash
/home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -m pytest <path>
```

## Design Commitments

- Keep `RolloutSample` as the prompt-level async unit. In the active profile,
  `gen_batch_size=1` and `rollout.n=8` mean one sample is one prompt with an
  `n`-rollout group.
- Keep the queue simple. It should transport routed `RolloutSample` payloads,
  not become an HPT-aware training component.
- `HptRolloutGate` decides RL versus SFT before queue insertion. It should not
  normalize schemas, compute actor loss, or assemble training batches.
- `HptBatchAssembler` turns routed payloads into learner-consumable mixed
  `DataProto` batches. This is the right place for schema normalization and
  HPT tensor fields.
- HPT is a wrapper around the base actor policy loss. Do not model HPT as a new
  peer value of `actor_rollout_ref.actor.policy_loss.loss_mode`; that field
  should continue to select base losses such as `vanilla`, `cispo`, or `gspo`.
- `tau*` is a verified multimodal trajectory, not just assistant tokens. Store
  enough transcript/image context to materialize the same kind of training row
  that rollout data uses.

## Implementation Style

Write clean, direct, debuggable code. "Clean" here means responsibilities are
obvious, modification points are easy to find, and abstractions exist because
they remove real complexity.

- Stay inside the user's requested scope. Do not edit files, change launcher
  arguments, create wrapper scripts, start or stop processes, clean artifacts,
  or run expensive commands unless the user explicitly asked for that action or
  approved it after a clear proposal.
- Prefer small classes/functions with one clear responsibility over broad
  helpers that quietly do routing, schema repair, and loss preparation together.
- Add a new abstraction only when its responsibility can be described in one
  short sentence.
- Keep HPT changes minimally invasive and feature gated. `async_hpt.enabled=false`
  should preserve the existing behavior.
- Do not solve code-structure problems with launcher-only changes. Conversely,
  do not change code when a launcher setting is truly the whole issue.
- Avoid broad `try/except` blocks, silent fallback, or "best effort" recovery in
  training-critical paths. They make batch corruption hard to detect.

## Testing Discipline

Use TDD for HPT changes, but make the tests resemble the RL run path. The goal
is to catch integration errors before an expensive training run, especially
silent batch corruption.

- Prefer tests that call existing veRL code paths such as materializers,
  assemblers, advantage helpers, loss-entry functions, and `DataProto` utilities.
- Build fixtures with realistic async RL shapes and fields: `RolloutSample`,
  `AgentLoopOutput`, `DataProto`, `uid`, `response_mask`, `rollout_log_probs`,
  `rm_scores`, `multi_modal_data`, and HPT tensor fields when relevant.
- Use mocks mainly for expensive external boundaries such as GPU workers, Ray
  actors, network services, or model servers. Do not mock the batch construction
  logic that the learner will actually consume.
- Add fail-closed tests for likely silent-distortion cases: schema mismatch,
  mask mismatch, missing or duplicate `prompt_uid`, invalid multimodal alignment,
  dummy SFT logprobs reaching loss reference logic, and padding weights affecting
  loss numerators or denominators.
- Treat full RL runs as final confirmation. They should not be the first place
  where route, schema, mask, or loss-reference bugs are discovered.

## Data And State Contracts

The training boundary must respect veRL's `DataProto` contract.

- Cross-worker learner inputs should ultimately be `DataProto` with aligned
  `TensorDict` batch fields and `np.ndarray` non-tensor fields.
- Queue payloads may remain `RolloutSample` containers, but any actor-loss
  visible value must become a tensor field in `DataProto.batch`.
- Use Pydantic for new in-process HPT metadata and payload contracts when it
  improves validation, especially route metadata, `tau*` records, and assembler
  input/output contracts. Do not rewrite existing Hydra/OmegaConf config systems
  just to use Pydantic.
- Keep metadata and loss-visible tensors separate. Debug metadata can live in
  route metadata or non-tensor fields; loss inputs such as `hpt_is_sft`,
  weights, denominators, masks, and divisors must be explicit tensor fields.

## Failure Policy

The most dangerous failure mode in deep learning code is silent distortion:
training keeps running while masks, weights, multimodal inputs, or references
are wrong. Prefer fail-closed behavior for conditions that can corrupt learning.

Raise immediately for errors such as:

- `DataProto` batch dimension or schema mismatch.
- `response_ids`, `response_mask`, logprob, reward, or HPT tensor shape mismatch.
- SFT routing without a materializable `tau*` when the configured fallback does
  not explicitly allow it.
- Multimodal placeholder tokens that do not match the image inputs.
- SFT rows whose dummy rollout logprobs could be used as the loss reference.
- HPT enabled with an unsupported base policy loss or aggregation mode.

Explicit fallback is allowed only when it is part of the design. It must log or
emit metrics and leave a visible marker such as missing-`tau*` metadata.

## HPT Guardrails

- SFT reference logprob is `current_log_prob.detach()` from the same actor
  forward. Do not hardcode ratio as constant `1.0`; that removes the gradient.
- RL rows use rollout-time logprobs as the old/reference policy anchor in the
  v1 profile.
- SFT rows must not be filtered or corrected using dummy rollout logprobs.
- Prompt-equal HPT aggregation belongs to `async_hpt.loss_aggregation`, not to
  the generic `actor_rollout_ref.actor.loss_agg_mode`.
- Padding must be HPT-aware. Padding rows need neutral masks, weights, and
  denominators so they do not affect loss numerators or denominators.
- Multimodal `tau*` materialization must make assistant/tool-call tokens the
  loss target and keep system/user/tool-result/screenshot content as context.

## Launcher Notes

The HPT launcher is a readable v1 profile, not an implementation substitute.
Keep comments near HPT-specific or intentionally changed settings. If a value is
unchanged from the plain RL launcher but HPT relies on it as an invariant, say so
explicitly instead of presenting it as a new HPT override.

Do not change runtime-shaping launcher arguments opportunistically. Smoke or
debug launchers must inherit the real RL/HPT launcher structure by default; only
test-target values such as model path, dataset path, run length, logging
namespace, or output directory may differ without separate approval.

Before changing launcher behavior, compare against the plain fully async RL
launcher and decide whether the difference is:

- an inherited invariant,
- an HPT-specific contract,
- a temporary v1 simplification, or
- an unrelated setting that should stay aligned with the baseline.
