#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEBOSWORLD_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROOT_DIR="$(cd "${WEBOSWORLD_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ENV_FILE="${ENV_FILE:-${SCRIPT_DIR}/.env}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi
export SEARCH_R1_ENV_FILE="${ENV_FILE}"

SCORING_MODE="${SCORING_MODE:-em}"
case "${SCORING_MODE}" in
  em|llm_judge) ;;
  *)
    echo "Invalid SCORING_MODE=${SCORING_MODE}. Expected 'em' or 'llm_judge'." >&2
    exit 1
    ;;
esac
if [[ "${SCORING_MODE}" == "llm_judge" ]]; then
  : "${OPENAI_API_KEY:?set OPENAI_API_KEY in the environment or ${ENV_FILE}}"
fi

STUDENT_MODEL_PATH="${STUDENT_MODEL_PATH:-${ROOT_DIR}/checkpoints/Qwen3-1.7B}"
TEACHER_MODEL_PATH="${TEACHER_MODEL_PATH:-${ROOT_DIR}/checkpoints/Qwen3-8B}"
TRAIN_DATA="${TRAIN_DATA:-${ROOT_DIR}/data/search_r1_processed_direct/train.parquet}"
VAL_DATA="${VAL_DATA:-${ROOT_DIR}/data/search_r1_processed_direct/test.parquet}"
TOOL_CONFIG="${TOOL_CONFIG:-${WEBOSWORLD_DIR}/config/tool_config/search_r1_tool_config.yaml}"
PROJECT_NAME="${PROJECT_NAME:-search_r1_async_skd}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_1p7b_to_8b_search_async_skd}"
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-${ROOT_DIR}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
VALIDATION_DATA_DIR="${VALIDATION_DATA_DIR:-${DEFAULT_LOCAL_DIR}/validation_data}"
SKD_LOG_DIR="${SKD_LOG_DIR:-${DEFAULT_LOCAL_DIR}/skd_logs}"

mkdir -p "${DEFAULT_LOCAL_DIR}" "${VALIDATION_DATA_DIR}" "${SKD_LOG_DIR}"
cd "${ROOT_DIR}"

ulimit -n 65535

SGLANG_NUMA_BIND_V2=0 \
SGLANG_ENABLE_TORCH_INFERENCE_MODE=1 \
HYDRA_FULL_ERROR=1 \
VERL_SKD_DEBUG=1 \
VERL_ASYNC_SKD_EVENT_LOG="${VERL_ASYNC_SKD_EVENT_LOG:-${SKD_LOG_DIR}/async_skd_events.jsonl}" \
VERL_ASYNC_SKD_CHUNK_LIVE_LOG="${VERL_ASYNC_SKD_CHUNK_LIVE_LOG:-${SKD_LOG_DIR}/async_skd_chunk_live.jsonl}" \
VERL_ASYNC_SKD_TURN_LOG="${VERL_ASYNC_SKD_TURN_LOG:-${SKD_LOG_DIR}/async_skd_turns.jsonl}" \
VERL_ASYNC_SKD_CHUNK_TRACE="${VERL_ASYNC_SKD_CHUNK_TRACE:-1}" \
VERL_ASYNC_SKD_CHUNK_TRACE_TOPK="${VERL_ASYNC_SKD_CHUNK_TRACE_TOPK:-5}" \
VERL_ASYNC_SKD_CHUNK_TRACE_MAX_TOKENS="${VERL_ASYNC_SKD_CHUNK_TRACE_MAX_TOKENS:-64}" \
"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    model_engine=veomni \
    "data.train_files=['${TRAIN_DATA}']" \
    "data.val_files=['${VAL_DATA}']" \
    data.val_batch_size=32 \
    data.return_raw_chat=True \
    data.train_batch_size=16 \
    data.max_prompt_length=4096 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=64 \
    data.truncation=error \
    data.shuffle=False \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    actor_rollout_ref.model.path="${STUDENT_MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.use_torch_compile=True \
    reward.custom_reward_function.path="${SCRIPT_DIR}/reward_fn_search_r1.py" \
    reward.custom_reward_function.name=compute_score \
    +reward.custom_reward_function.reward_kwargs.scoring_mode="${SCORING_MODE}" \
    +reward.custom_reward_function.reward_kwargs.dotenv_path="${ENV_FILE}" \
    distillation.enabled=True \
    distillation.n_gpus_per_node=4 \
    distillation.nnodes=1 \
    distillation.teacher_models.teacher_model.model_path="${TEACHER_MODEL_PATH}" \
    distillation.teacher_models.teacher_model.num_replicas=4 \
    distillation.teacher_models.teacher_model.inference.name=sglang \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1 \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.75 \
    distillation.teacher_models.teacher_model.inference.max_model_len=12288 \
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=12288 \
    distillation.teacher_models.teacher_model.inference.max_num_seqs=256 \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.sglang.attention_backend=triton \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.sglang.disable_piecewise_cuda_graph=True \
    distillation.distillation_loss.loss_mode=forward_kl_topk \
    distillation.distillation_loss.topk=128 \
    +distillation.distillation_loss.forward_kl_topk_impl=logsumexp_gather \
    distillation.distillation_loss.use_task_rewards=False \
    distillation.distillation_loss.use_policy_gradient=False \
    distillation.distillation_loss.loss_max_clamp=10.0 \
    distillation.distillation_loss.log_prob_min_clamp=-10.0 \
    distillation.skd.chunk_size=64 \
    distillation.skd.verify_top_k=5 \
    distillation.skd.max_chunks_per_sample=256 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.75 \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.max_model_len=12288 \
    actor_rollout_ref.rollout.max_num_batched_tokens=12288 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_piecewise_cuda_graph=True \
    actor_rollout_ref.rollout.agent.num_workers=4 \
    actor_rollout_ref.rollout.agent.default_agent_loop=skd_agent \
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl.experimental.async_skd.manager.AsyncSkdAgentLoopManager \
    +actor_rollout_ref.rollout.agent.async_skd_mode=lookahead \
    +actor_rollout_ref.rollout.agent.async_skd_teacher_sticky_carryover=True \
    +actor_rollout_ref.rollout.agent.async_skd_prefetch_limit=16 \
    +actor_rollout_ref.rollout.agent.async_skd_prefetch_worker_target=4 \
    +actor_rollout_ref.rollout.agent.async_skd_max_promoted_per_step=12 \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.top_k=20 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=4 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=4 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
    actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.calculate_entropy=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192 \
    actor_rollout_ref.actor.veomni.param_offload=True \
    actor_rollout_ref.actor.veomni.optimizer_offload=True \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=4 \
    actor_rollout_ref.actor.veomni.expert_parallel_size=1 \
    'trainer.logger=["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${DEFAULT_LOCAL_DIR}" \
    trainer.validation_data_dir="${VALIDATION_DATA_DIR}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.resume_mode=auto \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_epochs=5 \
    +trainer.use_legacy_worker_impl=disable \
    "$@"
