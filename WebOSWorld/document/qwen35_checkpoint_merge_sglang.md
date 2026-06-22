# Qwen3.5 Checkpoint Merge And SGLang Launch

This runbook covers Qwen3.5 VLM checkpoints saved as FSDP shards under
`checkpoints/*/global_step_*/actor`.

## When Merge Is Required

SGLang needs a Hugging Face style model directory with weight files such as
`model.safetensors`. A checkpoint directory is not directly serveable when:

- `actor/huggingface` contains only config, tokenizer, processor, or chat template files.
- `actor/model_world_size_*_rank_*.pt` files hold the actual weights.
- `actor/fsdp_config.json` reports an FSDP `world_size`.

For these checkpoints, merge into a separate directory named `actor_merged_hf`.
Do not overwrite `actor/huggingface`; it is the source of non-weight HF files.

## Merge Command

The standard merger command is:

```bash
cd /NHNHOME/OSWorld

PYTHONPATH=/NHNHOME/OSWorld \
/home/sogang_nlpy/miniconda3/envs/VLMeval/bin/python -m verl.model_merger merge \
  --backend fsdp \
  --local_dir /path/to/global_step_N/actor \
  --target_dir /path/to/global_step_N/actor_merged_hf \
  --trust-remote-code
```

On the current environment this can fail with:

```text
AttributeError: 'DeviceMesh' object has no attribute '_layout'
```

That failure is caused by incomplete PyTorch `DeviceMesh` metadata after
unpickling. For the observed Qwen3.5 checkpoints, `fsdp_config.json` has
`world_size=4` and all model tensors use `Shard(dim=0)`. In that case, use a
runtime-only patch to infer a 1-D FSDP mesh. This does not edit repository code.

```bash
cd /NHNHOME/OSWorld

PYTHONPATH=/NHNHOME/OSWorld \
/home/sogang_nlpy/miniconda3/envs/VLMeval/bin/python - <<'PY'
import numpy as np
from pathlib import Path
from torch.distributed.tensor import DTensor
from verl.model_merger.base_model_merger import ModelMergerConfig
from verl.model_merger.fsdp_model_merger import FSDPModelMerger

local_dir = "/path/to/global_step_N/actor"
target_dir = "/path/to/global_step_N/actor_merged_hf"

def patched_extract_device_mesh_info(self, state_dict, world_size):
    pivot_key = sorted(state_dict.keys())[0]
    weight = state_dict[pivot_key]
    if isinstance(weight, DTensor):
        try:
            device_mesh = weight.device_mesh
            return device_mesh.mesh, device_mesh.mesh_dim_names
        except Exception as exc:
            print(
                "Falling back to inferred FSDP mesh because DeviceMesh "
                f"metadata is incomplete: {exc!r}",
                flush=True,
            )
            return np.arange(world_size, dtype=np.int64), ("fsdp",)
    return np.arange(world_size, dtype=np.int64), ("fsdp",)

FSDPModelMerger._extract_device_mesh_info = patched_extract_device_mesh_info
config = ModelMergerConfig(
    operation="merge",
    backend="fsdp",
    local_dir=local_dir,
    hf_model_config_path=str(Path(local_dir) / "huggingface"),
    target_dir=target_dir,
    trust_remote_code=True,
)
merger = FSDPModelMerger(config)
merger.merge_and_save()
merger.cleanup()
print("MERGE_COMPLETE", flush=True)
PY
```

## Validation Checklist

After merge, verify the output directory contains:

- `model.safetensors`
- `config.json`
- `processor_config.json`
- `tokenizer.json`
- `tokenizer_config.json`
- `chat_template.jinja`

Then validate:

1. The merged key set equals the FSDP shard key set.
2. Every merged tensor is `torch.bfloat16`.
3. Every source DTensor placement is `Shard(dim=0)`.
4. Each merged tensor shape equals the rank-local shape concatenated across
   `world_size`.
5. Representative language and vision tensors exactly match a direct
   reconstruction from all rank shards.

For `HPT_main/qwen35_9b_hpt_tau_star_457_v1/global_step_33`, the strict check on
2026-06-22 produced:

```text
KEYSET_OK 760
DTYPE_COUNTS {'torch.bfloat16': 760}
PLACEMENT_COUNTS {'(Shard(dim=0),)': 760}
SAMPLE_VALUE_CHECKS_OK 8
```

The exact-value samples included:

- `lm_head.weight`
- `model.language_model.layers.0.linear_attn.in_proj_qkv.weight`
- `model.language_model.layers.11.self_attn.q_proj.weight`
- `model.language_model.layers.11.self_attn.k_norm.weight`
- `model.language_model.layers.31.mlp.down_proj.weight`
- `model.visual.patch_embed.proj.weight`
- `model.visual.blocks.0.attn.qkv.weight`
- `model.visual.merger.linear_fc2.weight`

## HPT Step 33 Artifact

Merged model:

```text
/NHNHOME/OSWorld/checkpoints/HPT_main/qwen35_9b_hpt_tau_star_457_v1/global_step_33/actor_merged_hf
```

The output has `model.safetensors` at about 18 GiB and loads as:

```text
config_class=Qwen3_5Config
model_type=qwen3_5
architectures=['Qwen3_5ForConditionalGeneration']
processor_class=Qwen3VLProcessor
```

## SGLang Launch

For the merged 9B Qwen3.5 VLM checkpoint on 8 GPU B200, use one full model
replica per GPU:

```text
TP=1
DP=8
```

This is the validated default for OSWorld/WebGym-style request parallelism. The
model is small enough to fit as a full replica on each B200, so `DP=8` gives
better request throughput than `TP=2, DP=4`.

The cache environment variables are required on this server because `/tmp` is
mounted with `noexec`. Without these cache paths, Triton JIT can fail during
warmup with:

```text
ImportError: /tmp/torchinductor_*/triton/.../__triton_launcher*.so: failed to map segment from shared object
```

```bash
mkdir -p \
  /NHNHOME/OSWorld/VLMEvalKit/logs \
  /NHNHOME/OSWorld/VLMEvalKit/.cache/sglang_qwen35_hpt_step33/{tmp,torchinductor,triton,torch_extensions}

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
SGLANG_NUMA_BIND_V2=0 \
SGLANG_ENABLE_TORCH_INFERENCE_MODE=1 \
PYTHONFAULTHANDLER=1 \
TORCH_SHOW_CPP_STACKTRACES=1 \
TMPDIR=/NHNHOME/OSWorld/VLMEvalKit/.cache/sglang_qwen35_hpt_step33/tmp \
TORCHINDUCTOR_CACHE_DIR=/NHNHOME/OSWorld/VLMEvalKit/.cache/sglang_qwen35_hpt_step33/torchinductor \
TRITON_CACHE_DIR=/NHNHOME/OSWorld/VLMEvalKit/.cache/sglang_qwen35_hpt_step33/triton \
TORCH_EXTENSIONS_DIR=/NHNHOME/OSWorld/VLMEvalKit/.cache/sglang_qwen35_hpt_step33/torch_extensions \
nohup /home/sogang_nlpy/miniconda3/envs/VLMeval/bin/sglang serve \
  --model-path /NHNHOME/OSWorld/checkpoints/HPT_main/qwen35_9b_hpt_tau_star_457_v1/global_step_33/actor_merged_hf \
  --host 0.0.0.0 \
  --port 30000 \
  --trust-remote-code \
  --enable-multimodal \
  --attention-backend triton \
  --mm-attention-backend triton_attn \
  --cuda-graph-max-bs 32 \
  --mem-fraction-static 0.7 \
  --tp-size 1 \
  --dp-size 8 \
  --log-level debug \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  > /NHNHOME/OSWorld/VLMEvalKit/logs/qwen35_hpt_step33_sglang.nohup.out 2>&1 &
```

The command serves:

```text
--model-path /NHNHOME/OSWorld/checkpoints/HPT_main/qwen35_9b_hpt_tau_star_457_v1/global_step_33/actor_merged_hf
--attention-backend triton
--mm-attention-backend triton_attn
--tp-size 1
--dp-size 8
--tool-call-parser qwen3_coder
--reasoning-parser qwen3
```

Check readiness with:

```bash
curl -sS http://127.0.0.1:30000/health
curl -sS http://127.0.0.1:30000/v1/models
```

## Validated Runtime Result

The `TP=1, DP=8` launch was validated on 2026-06-22 with:

```text
/health = 200
/v1/models returned actor_merged_hf
8 scheduler workers: scheduler_DP0 ... scheduler_DP7
```

Request checks passed:

- Plain text with `enable_thinking=false`: `finish_reason=stop`.
- Longer text with `enable_thinking=false`: `finish_reason=stop`.
- Thinking request with `max_tokens=8192`: `finish_reason=stop`,
  `reasoning_tokens=3109`, final answer returned.
- Multimodal 1920x1080 UI screenshot: `finish_reason=stop`, screenshot
  described correctly.
- Eight concurrent short text requests: all returned HTTP 200 and
  `finish_reason=stop`; logs selected workers 0 through 7.

For thinking requests, avoid small `max_tokens` values. A test with
`max_tokens=2048` used the full budget on reasoning and stopped with
`finish_reason=length` before producing final content. Use `max_tokens=8192`
when `enable_thinking=true`, or set `enable_thinking=false` for direct answers.
