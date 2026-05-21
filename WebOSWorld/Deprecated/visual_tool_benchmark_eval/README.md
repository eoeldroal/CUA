# Visual Tool Benchmark Eval

Standalone benchmark evaluator for visual tool-use checkpoints on:

- `vstar`
- `hrbench_4k`
- `hrbench_8k`
- `chartqapro`

This evaluator does **not** use the VERL trainer or validation path. It runs a
plain sample-level loop:

1. load benchmark rows
2. send OpenAI-compatible chat messages to SGLang
3. let SGLang apply the configured DeepEyes chat template and multimodal preprocessing internally
4. execute the same `image_zoom_in_tool` schema/config used in training
5. parse either OpenAI tool calls or raw `<tool_call>...</tool_call>` blocks
6. append tool outputs back to the conversation
7. score the final transcript with benchmark-specific logic

## 1. Launch SGLang Server

```bash
cd /NHNHOME/OSWorld

export PATH="/home/sogang_nlpy/miniconda3/bin:/home/sogang_nlpy/miniconda3/condabin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
eval "$(/home/sogang_nlpy/miniconda3/bin/conda shell.bash hook)"
conda activate bench
hash -r

export PYTHON_BIN=/home/sogang_nlpy/miniconda3/envs/bench/bin/python
export MODEL_PATH=/NHNHOME/OSWorld/checkpoints/verl_deepeyes_qwen3_vl_tool/qwen3_vl_2b_to_8b_async_skd_chart_only/global_step_50/actor/huggingface
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

bash WebOSWorld/Deprecated/visual_tool_benchmark_eval/launch_qwen3_vl_sglang_server.sh
```

The launch script uses the verified SGLang server entrypoint directly:
`python -m sglang.launch_server`. Data parallelism is configured with
SGLang's own `--data-parallel-size` and `--load-balance-method` arguments
instead of manually starting workers and routing between them.

Defaults:

- initial benchmark images are provided as OpenAI-compatible `image_url`
  multimodal content
- original benchmark questions and answer choices are preserved
- the image zoom-in tool schema is always provided; the model may call it when
  it wants a closer crop
- exact `actor_rollout_ref.model.custom_chat_template` extracted from `recipe/deepeyes/configs/deepeyes_multiturn_grpo.yaml`
- server-side `--tool-call-parser hermes`; the evaluator still accepts raw XML as a fallback
- `tensor_parallel_size=1`, `data_parallel_size=8`, `load_balance_method=round_robin`
- `max_running_requests=256`, `max_queued_requests=8192`
- `context_length=24580`, `max_total_tokens=32768`,
  `prefill_max_requests=64`
- `attention_backend=triton`, `mm_attention_backend=triton_attn`

Health checks:

```bash
curl http://127.0.0.1:30000/health
curl http://127.0.0.1:30000/v1/models
```

Sources:

- https://docs.sglang.io/docs/basic_usage/openai_api_vision
- https://docs.sglang.io/docs/basic_usage/qwen3_vl
- https://docs.sglang.io/docs/advanced_features/tool_parser
- https://sgl-project.github.io/advanced_features/sgl_model_gateway.html

## 2. Run benchmark evaluation

```bash
python -m WebOSWorld.Deprecated.visual_tool_benchmark_eval.standalone_eval \
  --server-base-url http://127.0.0.1:30000/v1 \
  --model /NHNHOME/OSWorld/checkpoints/Qwen3-VL-2B-Thinking \
  --benchmarks vstar hrbench_4k hrbench_8k chartqapro \
  --rollout-dump-dir /NHNHOME/OSWorld/checkpoints/benchmark_eval_dumps \
  --output-jsonl /tmp/visual_tool_eval.jsonl \
  --summary-json /tmp/visual_tool_eval_summary.json
```

## Notes

- Concurrency is controlled with `--max-concurrency`; this is independent from
  trainer batch size.
- Evaluation uses SGLang's OpenAI-compatible chat API only. This keeps
  chat-template application, multimodal preprocessing, tool-call parsing, and
  request serialization inside the serving library instead of reimplementing
  them in the evaluator.
- Evaluation always uses the benchmark-style setting: original image first,
  original benchmark prompt, tool schema available, optional model-initiated
  zoom-in calls, and benchmark-specific final-answer scoring.
- Tool parsing and tool-response formatting are matched to the DeepEyes training
  path, not to SGLang's generic Qwen tool-calling defaults.
- Tool responses include image content before text, matching the training
  rollout order.
- By default, evaluation uses `num_generations=4`, `temperature=0.6`,
  `top_p=0.95`, `max_tokens=16384`, and requests `enable_thinking=True`.
- Evaluation also enforces a global `response_length_budget=16384` across the
  whole multi-turn trajectory, matching training semantics more closely than a
  per-turn generation cap.
- Tool response text truncation also follows the training path defaults:
  `max_tool_response_length=256`, `tool_response_truncate_side=middle`.
- `--rollout-dump-dir` writes trainer-style JSONL dumps per benchmark plus a
  summary JSON. The dump excludes raw image bytes and keeps prompt text,
  transcript, tool events, and metrics.
- `chartqapro` uses relaxed matching logic adapted from the local benchmark eval
  helper.
- `vstar` and `hrbench_*` are evaluated as multiple-choice accuracy.
