# Agent Notes for This VLMEvalKit Fork

This fork is being used to evaluate and extend VLMEvalKit for tool-using VLM experiments.

## Current Workstream

- Keep VLMEvalKit as the benchmark driver for dataset loading, prompt construction, result dumping, judge LLM evaluation, and reuse/status tracking.
- Do not treat this fork as the primary home of the agent runtime. The preferred long-term direction is to plug an external tool-using agent into VLMEvalKit through a thin wrapper.
- Reuse existing VLMEvalKit behavior whenever possible. Only replace the model execution layer when the benchmark requires multi-turn tool use.

## Domain Guide

- **Agentic VLM integration**:
  [docs/en/AgenticVLMIntegration.md](/NHNHOME/OSWorld/VLMEvalKit/docs/en/AgenticVLMIntegration.md)
  - Read this before changing the tool-using VLM stack, ARM-Thinker integration, or image zoom tool flow.
- **Tool format alignment**:
  [docs/en/ToolFormatAlignment.md](/NHNHOME/OSWorld/VLMEvalKit/docs/en/ToolFormatAlignment.md)
  - Read this before changing tool-call prompts, parser expectations, or schema alignment between ARM_thinker and DeepEyes-style loops.

## Target Architecture

- The benchmark input is still the standard VLMEvalKit sample: image(s) plus text query.
- The model side may become multi-turn and tool-using:
  - model inference
  - tool call
  - tool result
  - model inference
  - repeat until final answer
- The final output returned to VLMEvalKit should still be a normal prediction string.
- If available, preserve agent traces in `extra_records` instead of changing existing evaluator logic.

## Preferred Integration Strategy

- Prefer an external OpenAI-compatible or wrapper-based agent service over deep changes to dataset or evaluator code.
- Follow the existing `ARM_thinker` pattern when a benchmark needs real tool execution.
- For GUI-style tasks, distinguish between:
  - benchmarks that only require an action string or coordinates as the final answer
  - true agentic tasks that need real tool execution across multiple turns

## Current Benchmark Focus

- Primary local model target: the local Qwen3-VL-2B-Thinking checkpoint under `checkpoints/`.
- Near-term benchmark targets: `VStarBench` and `HRBench4K`.
- Use config-based model definitions for local checkpoints instead of overwriting stock preset names in `vlmeval/config.py`.

## Execution Assumptions

- Thinking models should preserve reasoning-aware handling such as `SPLIT_THINK=True`.
- Long or tool-augmented outputs should prefer `PRED_FORMAT=tsv`.
- If aggressive multi-GPU utilization is needed for tool-using evaluation, prefer moving the scheduling burden into the external agent service rather than forcing VLMEvalKit local runners to own the full loop.

## What Not To Do

- Do not rewrite existing benchmark evaluators unless the tool-use benchmark truly needs new scoring logic.
- Do not couple benchmark definitions to one-off local experiments.
- Do not assume that `vllm` or `transformers` must disappear; they may still be used inside the external agent runtime even if VLMEvalKit no longer calls them directly as a local backend.
