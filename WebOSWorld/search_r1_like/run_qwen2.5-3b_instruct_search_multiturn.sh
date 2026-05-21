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

CONFIG_PATH="${SCRIPT_DIR}/config"
TOOL_CONFIG="${TOOL_CONFIG:-${WEBOSWORLD_DIR}/config/tool_config/search_r1_tool_config.yaml}"
TRAIN_DATA="${TRAIN_DATA:-${ROOT_DIR}/data/search_r1_processed_direct/train.parquet}"
VAL_DATA="${VAL_DATA:-${ROOT_DIR}/data/search_r1_processed_direct/test.parquet}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}"
PROJECT_NAME="${PROJECT_NAME:-search_r1_like_async_rl}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen2.5-3b-instruct-search-multiturn}"
DEFAULT_LOCAL_DIR="${DEFAULT_LOCAL_DIR:-${ROOT_DIR}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
VALIDATION_DATA_DIR="${VALIDATION_DATA_DIR:-${DEFAULT_LOCAL_DIR}/validation_data}"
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

mkdir -p "${DEFAULT_LOCAL_DIR}" "${VALIDATION_DATA_DIR}"
cd "${ROOT_DIR}"

ulimit -n 65535

"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    --config-path="${CONFIG_PATH}" \
    --config-name="search_multiturn_grpo" \
    algorithm.adv_estimator=grpo \
    data.train_batch_size=512 \
    data.val_batch_size=256 \
    data.max_prompt_length=4096 \
    data.max_response_length=3000 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.max_model_len=15000 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    'trainer.logger=["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${DEFAULT_LOCAL_DIR}" \
    trainer.validation_data_dir="${VALIDATION_DATA_DIR}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=50 \
    trainer.total_epochs=1 \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG}" \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    reward.custom_reward_function.path="${SCRIPT_DIR}/reward_fn_search_r1.py" \
    reward.custom_reward_function.name=compute_score \
    +reward.custom_reward_function.reward_kwargs.scoring_mode="${SCORING_MODE}" \
    +reward.custom_reward_function.reward_kwargs.dotenv_path="${ENV_FILE}" \
    "$@"
