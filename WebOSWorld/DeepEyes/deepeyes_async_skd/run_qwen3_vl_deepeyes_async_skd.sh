#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

ENV_FILE="${ENV_FILE:-${ROOT_DIR}/.env}"
if [[ -f "${ENV_FILE}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set +a
fi

: "${OPENAI_API_KEY:?set OPENAI_API_KEY in the environment or ${ENV_FILE}}"

QWEN3_VL_2B_PATH="${QWEN3_VL_2B_PATH:-/NHNHOME/OSWorld/checkpoints/Qwen3-VL-2B-Thinking}"
QWEN3_VL_TEACHER_PATH="${QWEN3_VL_TEACHER_PATH:-/NHNHOME/OSWorld/checkpoints/Qwen3-VL-32B-Thinking}"
DEEPEYES_DATA_DIR="${DEEPEYES_DATA_DIR:-/NHNHOME/OSWorld/data/DeepEyes-Datasets-47k}"
DEEPEYES_AGENT_NAME="${DEEPEYES_AGENT_NAME:-skd_agent}"
DEEPEYES_TEACHER_SYSTEM_PROMPT_PATH="${DEEPEYES_TEACHER_SYSTEM_PROMPT_PATH:-${SCRIPT_DIR}/teacher_system_prompt_chart_tool_use.txt}"

PROJECT_NAME="${PROJECT_NAME:-verl_deepeyes_qwen3_vl_tool}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_vl_2b_to_8b_async_skd_chart_only}"
RUN_DIR="/NHNHOME/OSWorld/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}"
SKD_LOG_DIR="${SKD_LOG_DIR:-${RUN_DIR}/skd_logs}"
TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/home/sogang_nlpy/.cache/verl_torchinductor}"
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/home/sogang_nlpy/.cache/verl_triton}"
TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/home/sogang_nlpy/.cache/verl_torch_extensions}"

DEFAULT_TRAIN_FILES="['${DEEPEYES_DATA_DIR}/data_v0.8_visual_toolbox_v2.parquet']"

if [[ -n "${DEEPEYES_TRAIN_FILES:-}" ]]; then
    TRAIN_FILES_ARG="${DEEPEYES_TRAIN_FILES}"
elif [[ -n "${DEEPEYES_TRAIN_FILE:-}" ]]; then
    TRAIN_FILES_ARG="${DEEPEYES_TRAIN_FILE}"
else
    TRAIN_FILES_ARG="${DEFAULT_TRAIN_FILES}"
fi

mkdir -p "${SKD_LOG_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"

if [[ -n "${DEEPEYES_VAL_FILES:-}" ]]; then
    VAL_FILES_ARG="${DEEPEYES_VAL_FILES}"
elif [[ -n "${DEEPEYES_VAL_FILE:-}" ]]; then
    VAL_FILES_ARG="${DEEPEYES_VAL_FILE}"
else
    VAL_FILES_ARG="${DEEPEYES_DATA_DIR}/data_v0.8_visual_toolbox_v2.parquet"
fi

SGLANG_NUMA_BIND_V2=0 \
SGLANG_ENABLE_TORCH_INFERENCE_MODE=1 \
HYDRA_FULL_ERROR=1 \
OPENAI_API_KEY="${OPENAI_API_KEY}" \
DEEPEYES_AGENT_NAME="${DEEPEYES_AGENT_NAME}" \
TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR}" \
TRITON_CACHE_DIR="${TRITON_CACHE_DIR}" \
TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR}" \
VERL_SKD_DEBUG=1 \
VERL_ASYNC_SKD_EVENT_LOG="${VERL_ASYNC_SKD_EVENT_LOG:-${SKD_LOG_DIR}/async_skd_events.jsonl}" \
VERL_ASYNC_SKD_CHUNK_LIVE_LOG="${VERL_ASYNC_SKD_CHUNK_LIVE_LOG:-${SKD_LOG_DIR}/async_skd_chunk_live.jsonl}" \
VERL_ASYNC_SKD_TURN_LOG="${VERL_ASYNC_SKD_TURN_LOG:-${SKD_LOG_DIR}/async_skd_turns.jsonl}" \
VERL_ASYNC_SKD_CHUNK_TRACE="${VERL_ASYNC_SKD_CHUNK_TRACE:-1}" \
VERL_ASYNC_SKD_CHUNK_TRACE_TOPK="${VERL_ASYNC_SKD_CHUNK_TRACE_TOPK:-5}" \
VERL_ASYNC_SKD_CHUNK_TRACE_MAX_TOKENS="${VERL_ASYNC_SKD_CHUNK_TRACE_MAX_TOKENS:-64}" \
"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    --config-path="${ROOT_DIR}/recipe/deepeyes/configs" \
    --config-name=deepeyes_multiturn_grpo \
    "data.train_files=${TRAIN_FILES_ARG}" \
    "data.val_files=${VAL_FILES_ARG}" \
    data.custom_cls.path="${SCRIPT_DIR}/deepeyes_fixed.py" \
    data.custom_cls.name=CustomRLHFDataset \
    data.tool_config_path="${ROOT_DIR}/recipe/deepeyes/configs/image_zoom_in_tool_config.yaml" \
    data.train_batch_size=32 \
    data.max_prompt_length=8192 \
    data.max_response_length=8192 \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=False \
    data.filter_overlong_prompts_workers=64 \
    data.truncation=error \
    data.shuffle=False \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.0 \
    actor_rollout_ref.model.path="${QWEN3_VL_2B_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.use_torch_compile=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.calculate_entropy=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    "actor_rollout_ref.actor.checkpoint.save_contents=['model','hf_model','optimizer','extra']" \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.max_model_len=24580 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=triton_attn \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_piecewise_cuda_graph=True \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=15 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=15 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${ROOT_DIR}/recipe/deepeyes/configs/image_zoom_in_tool_config.yaml" \
    actor_rollout_ref.rollout.agent.num_workers=4 \
    actor_rollout_ref.rollout.agent.default_agent_loop=skd_agent \
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl.experimental.async_skd.manager.AsyncSkdAgentLoopManager \
    +actor_rollout_ref.rollout.agent.async_skd_mode=lookahead \
    +actor_rollout_ref.rollout.agent.async_skd_teacher_sticky_carryover=True \
    +actor_rollout_ref.rollout.agent.async_skd_prefetch_limit=32 \
    +actor_rollout_ref.rollout.agent.async_skd_prefetch_worker_target=8 \
    +actor_rollout_ref.rollout.agent.async_skd_max_promoted_per_step=24 \
    custom_reward_function.path="${SCRIPT_DIR}/deepeyes_fixed.py" \
    custom_reward_function.name=compute_score \
    distillation.enabled=True \
    distillation.n_gpus_per_node=4 \
    distillation.nnodes=1 \
    distillation.teacher_models.teacher_model.model_path="${QWEN3_VL_TEACHER_PATH}" \
    distillation.teacher_models.teacher_model.num_replicas=4 \
    distillation.teacher_models.teacher_model.inference.name=sglang \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1 \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.8 \
    distillation.teacher_models.teacher_model.inference.max_model_len=28676 \
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=36864 \
    distillation.teacher_models.teacher_model.inference.max_num_seqs=256 \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.sglang.attention_backend=triton \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.sglang.mm_attention_backend=triton_attn \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.sglang.disable_piecewise_cuda_graph=True \
    distillation.distillation_loss.loss_mode=forward_kl_topk \
    distillation.distillation_loss.topk=256 \
    +distillation.distillation_loss.forward_kl_topk_impl=logsumexp_gather \
    distillation.distillation_loss.use_task_rewards=False \
    distillation.distillation_loss.use_policy_gradient=False \
    distillation.distillation_loss.loss_max_clamp=10.0 \
    distillation.distillation_loss.log_prob_min_clamp=-10.0 \
    distillation.skd.chunk_size=128 \
    distillation.skd.verify_top_k=3 \
    distillation.skd.max_chunks_per_sample=64 \
    distillation.skd.teacher_system_prompt_path="${DEEPEYES_TEACHER_SYSTEM_PROMPT_PATH}" \
    reward.num_workers=32 \
    trainer.critic_warmup=0 \
    "trainer.logger=['console','wandb']" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.resume_mode=auto \
    trainer.save_freq=10 \
    trainer.test_freq=-1 \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${RUN_DIR}" \
    trainer.total_epochs=1 \
    +trainer.use_legacy_worker_impl=disable \
    "$@"
