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
  _search_r1_restore_xtrace=0
  case "$-" in
    *x*)
      _search_r1_restore_xtrace=1
      set +x
      ;;
  esac
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
  if [[ "${_search_r1_restore_xtrace}" == "1" ]]; then
    set -x
  fi
fi
export SEARCH_R1_ENV_FILE="${ENV_FILE}"

SCORING_MODE="${SCORING_MODE:-em}"
LLM_JUDGE_PROVIDER="${LLM_JUDGE_PROVIDER:-gemini}"
LLM_JUDGE_MODEL="${LLM_JUDGE_MODEL:-gemini-2.5-flash-lite}"
case "${SCORING_MODE}" in
  em|llm_judge) ;;
  *)
    echo "Invalid SCORING_MODE=${SCORING_MODE}. Expected 'em' or 'llm_judge'." >&2
    exit 1
    ;;
esac
if [[ "${SCORING_MODE}" == "llm_judge" ]]; then
  case "${LLM_JUDGE_PROVIDER}" in
    openai)
      : "${OPENAI_API_KEY:?set OPENAI_API_KEY in the environment or ${ENV_FILE}}"
      ;;
    gemini)
      if [[ -z "${GEMINI_API_KEY:-}" && -z "${GOOGLE_API_KEY:-}" ]]; then
        echo "Set GEMINI_API_KEY or GOOGLE_API_KEY in the environment or ${ENV_FILE} for Gemini judge." >&2
        exit 1
      fi
      ;;
    *)
      echo "Invalid LLM_JUDGE_PROVIDER=${LLM_JUDGE_PROVIDER}. Expected 'openai' or 'gemini'." >&2
      exit 1
      ;;
  esac
fi

STUDENT_MODEL_PATH="${STUDENT_MODEL_PATH:-${ROOT_DIR}/checkpoints/Qwen3-1.7B}"
TEACHER_MODEL_PATH="${TEACHER_MODEL_PATH:-${ROOT_DIR}/checkpoints/Qwen3-32B}"
TRAIN_DATA="${TRAIN_DATA:-${ROOT_DIR}/data/search_r1_processed_direct/train.parquet}"
TOOL_CONFIG="${TOOL_CONFIG:-${WEBOSWORLD_DIR}/config/tool_config/search_r1_tool_config.yaml}"
SEARCH_R1_TEACHER_SYSTEM_PROMPT_PATH="${SEARCH_R1_TEACHER_SYSTEM_PROMPT_PATH:-${SCRIPT_DIR}/teacher_system_prompt_search_tool_use.txt}"
PROJECT_NAME="${PROJECT_NAME:-search_r1_async_skd}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_1p7b_to_32b_search_async_skd}"
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-${ROOT_DIR}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
SKD_LOG_DIR="${SKD_LOG_DIR:-${DEFAULT_LOCAL_DIR}/skd_logs/${RUN_STAMP}}"
SEARCH_R1_AGENT_NAME="${SEARCH_R1_AGENT_NAME:-skd_agent}"

mkdir -p "${DEFAULT_LOCAL_DIR}" "${SKD_LOG_DIR}"
cd "${ROOT_DIR}"

ulimit -n 65535

SGLANG_NUMA_BIND_V2=0 \
SGLANG_ENABLE_TORCH_INFERENCE_MODE=1 \
HYDRA_FULL_ERROR=1 \
VERL_SKD_DEBUG=1 \
SEARCH_R1_AGENT_NAME="${SEARCH_R1_AGENT_NAME}" \
VERL_ASYNC_SKD_EVENT_LOG="${VERL_ASYNC_SKD_EVENT_LOG:-${SKD_LOG_DIR}/async_skd_events.jsonl}" \
VERL_ASYNC_SKD_CHUNK_LIVE_LOG="${VERL_ASYNC_SKD_CHUNK_LIVE_LOG:-${SKD_LOG_DIR}/async_skd_chunk_live.jsonl}" \
VERL_ASYNC_SKD_TURN_LOG="${VERL_ASYNC_SKD_TURN_LOG:-${SKD_LOG_DIR}/async_skd_turns.jsonl}" \
VERL_ASYNC_SKD_CHUNK_TRACE="${VERL_ASYNC_SKD_CHUNK_TRACE:-1}" \
VERL_ASYNC_SKD_CHUNK_TRACE_TOPK="${VERL_ASYNC_SKD_CHUNK_TRACE_TOPK:-5}" \
VERL_ASYNC_SKD_CHUNK_TRACE_MAX_TOKENS="${VERL_ASYNC_SKD_CHUNK_TRACE_MAX_TOKENS:-64}" \
"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    "data.train_files=['${TRAIN_DATA}']" \
    data.return_raw_chat=True \
    data.custom_cls.path="${SCRIPT_DIR}/search_r1_fixed.py" \
    data.custom_cls.name=CustomRLHFDataset \
    data.train_batch_size=32 \
    data.max_prompt_length=8192 \
    data.max_response_length=16384 \
    data.filter_overlong_prompts=False \
    data.filter_overlong_prompts_workers=64 \
    data.truncation=error \
    data.shuffle=False \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.0 \
    algorithm.use_kl_in_reward=False \
    actor_rollout_ref.model.path="${STUDENT_MODEL_PATH}" \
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
    reward.custom_reward_function.path="${SCRIPT_DIR}/reward_fn_search_r1.py" \
    reward.custom_reward_function.name=compute_score \
    +reward.custom_reward_function.reward_kwargs.scoring_mode="${SCORING_MODE}" \
    +reward.custom_reward_function.reward_kwargs.dotenv_path="${ENV_FILE}" \
    +reward.custom_reward_function.reward_kwargs.llm_judge_provider="${LLM_JUDGE_PROVIDER}" \
    +reward.custom_reward_function.reward_kwargs.llm_judge_model="${LLM_JUDGE_MODEL}" \
    distillation.enabled=True \
    distillation.n_gpus_per_node=4 \
    distillation.nnodes=1 \
    distillation.teacher_models.teacher_model.model_path="${TEACHER_MODEL_PATH}" \
    distillation.teacher_models.teacher_model.num_replicas=4 \
    distillation.teacher_models.teacher_model.inference.name=sglang \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1 \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.8 \
    distillation.teacher_models.teacher_model.inference.max_model_len=28676 \
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=36864 \
    distillation.teacher_models.teacher_model.inference.max_num_seqs=256 \
    +distillation.teacher_models.teacher_model.inference.engine_kwargs.sglang.attention_backend=triton \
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
    distillation.skd.max_chunks_per_sample=256 \
    distillation.skd.teacher_system_prompt_path="${SEARCH_R1_TEACHER_SYSTEM_PROMPT_PATH}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.max_model_len=24580 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=triton_attn \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_piecewise_cuda_graph=True \
    actor_rollout_ref.rollout.agent.num_workers=4 \
    actor_rollout_ref.rollout.agent.default_agent_loop=skd_agent \
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl.experimental.async_skd.manager.AsyncSkdAgentLoopManager \
    +actor_rollout_ref.rollout.agent.async_skd_mode=lookahead \
    +actor_rollout_ref.rollout.agent.async_skd_teacher_sticky_carryover=True \
    +actor_rollout_ref.rollout.agent.async_skd_prefetch_limit=32 \
    +actor_rollout_ref.rollout.agent.async_skd_prefetch_worker_target=8 \
    +actor_rollout_ref.rollout.agent.async_skd_max_promoted_per_step=24 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=15 \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=15 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    reward.num_workers=32 \
    trainer.critic_warmup=0 \
    'trainer.logger=["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${DEFAULT_LOCAL_DIR}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.resume_mode=auto \
    trainer.save_freq=10 \
    trainer.total_epochs=5 \
    +trainer.use_legacy_worker_impl=disable \
    "$@"
