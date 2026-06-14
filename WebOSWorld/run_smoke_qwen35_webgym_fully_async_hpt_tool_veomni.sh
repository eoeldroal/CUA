#!/usr/bin/env bash
set -xeuo pipefail

# Smoke launcher for the async HPT WebGym path.
#
# This is intentionally separate from the long-running HPT launcher. It keeps
# the same HPT contracts but uses a small mixed unified parquet and the 0.8B
# Qwen3.5 model so we can exercise the real fully-async RL path before paying
# for a full training run. The default dataset contains all currently accepted
# tau* rows plus complexity 1-2 missing-tau rows, and starts with
# tau/missing/tau/missing so a short smoke run checks both branches.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="${VERL_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${VERL_ROOT}"

RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

WEBGYM_HPT_DATASET_DIR="${WEBGYM_HPT_DATASET_DIR:-${VERL_ROOT}/data/webgym_hpt_smoke_qwen37_tau_mixed_50_c12_missing}"
WEBGYM_TOOL_CONFIG_PATH="${WEBGYM_TOOL_CONFIG_PATH:-${VERL_ROOT}/WebOSWorld/config/tool_config/webgym_rl_tool_config.yaml}"
WEBGYM_SYSTEM_PROMPT_PATH="${WEBGYM_SYSTEM_PROMPT_PATH:-${VERL_ROOT}/WebOSWorld/webgym_rl/system_prompt_webgym_rl_action_named.txt}"
WEBGYM_INITIAL_MODEL_PATH="${WEBGYM_INITIAL_MODEL_PATH:-${VERL_ROOT}/models/Qwen3.5-0.8B}"
WEBGYM_EXPERIMENT_NAME="${WEBGYM_EXPERIMENT_NAME:-smoke_qwen35_0_8b_hpt_webgym_qwen37_tau_mixed_50_c12_missing}"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-${VERL_ROOT}/logs/rollout_data/smoke_qwen35_webgym_fully_async_hpt_tool_veomni_${RUN_TIMESTAMP}}"

if [[ ! -f "${WEBGYM_HPT_DATASET_DIR}/train.parquet" ]]; then
    echo "Missing smoke train parquet: ${WEBGYM_HPT_DATASET_DIR}/train.parquet" >&2
    exit 1
fi

if [[ ! -f "${WEBGYM_HPT_DATASET_DIR}/val.parquet" ]]; then
    echo "Missing smoke val parquet: ${WEBGYM_HPT_DATASET_DIR}/val.parquet" >&2
    exit 1
fi

if [[ ! -e "${WEBGYM_INITIAL_MODEL_PATH}" ]]; then
    cat >&2 <<EOF
Missing smoke model path: ${WEBGYM_INITIAL_MODEL_PATH}

Download it with:
  /home/sogang_nlpy/miniconda3/envs/skd-cudnn/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="Qwen/Qwen3.5-0.8B", local_dir="${VERL_ROOT}/models/Qwen3.5-0.8B")'

Or override WEBGYM_INITIAL_MODEL_PATH with an existing local path or Hugging Face repo id.
EOF
    exit 1
fi

HPT_BASE_POLICY_LOSS_MODE="${HPT_BASE_POLICY_LOSS_MODE:-vanilla}"

HPT_ALGORITHM_ARGS=(
    # HPT v1 uses GRPO for advantage estimation, but keeps policy_loss.loss_mode
    # as a base veRL token objective. Do not set policy_loss.loss_mode=grpo.
    algorithm.adv_estimator=grpo
    algorithm.norm_adv_by_std_in_grpo=False
    algorithm.use_kl_in_reward=False
)

HPT_ROLLOUT_CORRECTION_ARGS=(
    # Keep rollout correction neutral. SFT rows have dummy rollout_log_probs for
    # schema only, so bypass/IS/RS must not inspect or rewrite them.
    algorithm.rollout_correction.bypass_mode=False
    algorithm.rollout_correction.rollout_is=null
    algorithm.rollout_correction.rollout_rs=null
)

HPT_CONFIG_ARGS=(
    # Force SFT routing in the smoke profile. Rows with tau_messages exercise
    # the SFT materialization/loss path; rows without tau_messages must visibly
    # fall back to generated RL rollout with missing-tau metrics.
    async_hpt.enabled=True
    async_hpt.gamma=1.0
    "async_hpt.tau_dataset_path=${WEBGYM_HPT_DATASET_DIR}/train.parquet"
    async_hpt.tau_messages_key=tau_messages
)

HPT_SAMPLE_SHAPE_ARGS=(
    # Keep the active HPT sample shape: one RolloutSample is one prompt repeated
    # rollout.n times. Throughput still comes from multiple in-flight samples.
    data.gen_batch_size=1
    actor_rollout_ref.rollout.n=8
)

HPT_ACTOR_ARGS=(
    "actor_rollout_ref.actor.policy_loss.loss_mode=${HPT_BASE_POLICY_LOSS_MODE}"
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_coef=0.0
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0

    # Generic veRL aggregation remains token-mean. HPT prompt_equal aggregation
    # is controlled only by async_hpt.loss_aggregation.
    actor_rollout_ref.actor.loss_agg_mode=token-mean

    # Vanilla PPO-style clipping for the v1 HPT smoke profile.
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.2
)

HPT_ROLLOUT_LOGPROB_ARGS=(
    # Mandatory for HPT RL rows. SFT rows carry a dummy tensor for schema only;
    # the HPT loss wrapper replaces their reference with current log_prob.detach().
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=38401
)

HPT_ASYNC_ARGS=(
    async_training.staleness_threshold=0.5
    async_training.trigger_parameter_sync_step=2
    async_training.require_batches=1
    async_training.partial_rollout=False
    async_training.use_trainer_do_validate=False
)

SGLANG_NUMA_BIND_V2=0 \
SGLANG_ENABLE_TORCH_INFERENCE_MODE=1 \
HYDRA_FULL_ERROR=1 \
WEB_OSGYM_UNIT_TRACE=1 \
WEB_OSGYM_TOOL_TRACE_DIR="${ROLLOUT_DATA_DIR}" \
python -m verl.experimental.fully_async_policy.fully_async_main \
    model_engine=veomni \
    "data.train_files=['${WEBGYM_HPT_DATASET_DIR}/train.parquet']" \
    "data.val_files=['${WEBGYM_HPT_DATASET_DIR}/val.parquet']" \
    data.prompt_key=prompt \
    data.truncation=error \
    data.max_prompt_length=3072 \
    data.max_response_length=51200 \
    data.filter_overlong_prompts=False \
    data.filter_overlong_prompts_workers=64 \
    data.train_batch_size=0 \
    "${HPT_SAMPLE_SHAPE_ARGS[@]}" \
    data.return_raw_chat=True \
    data.shuffle=False \
    "${HPT_ALGORITHM_ARGS[@]}" \
    "${HPT_ROLLOUT_CORRECTION_ARGS[@]}" \
    "${HPT_CONFIG_ARGS[@]}" \
    actor_rollout_ref.hybrid_engine=False \
    "actor_rollout_ref.model.path=${WEBGYM_INITIAL_MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.use_torch_compile=True \
    "${HPT_ACTOR_ARGS[@]}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.total_training_steps=50 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 \
    actor_rollout_ref.actor.use_single_actor_mini_batch=True \
    actor_rollout_ref.actor.veomni.param_offload=True \
    actor_rollout_ref.actor.veomni.optimizer_offload=True \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=4 \
    actor_rollout_ref.actor.veomni.expert_parallel_size=1 \
    actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=38401 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
    actor_rollout_ref.rollout.max_model_len=98304 \
    actor_rollout_ref.rollout.max_num_batched_tokens=98304 \
    actor_rollout_ref.rollout.max_num_seqs=512 \
    actor_rollout_ref.rollout.temperature=0.6 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=fa4 \
    actor_rollout_ref.rollout.skip_tokenizer_init=False \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    "${HPT_ROLLOUT_LOGPROB_ARGS[@]}" \
    +actor_rollout_ref.rollout.custom.enable_qwen3_coder_structured_output=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=30 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=30 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_response_tokens=8192 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=5 \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=${WEBGYM_TOOL_CONFIG_PATH}" \
    "actor_rollout_ref.rollout.multi_turn.system_prompt_path=${WEBGYM_SYSTEM_PROMPT_PATH}" \
    actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
    actor_rollout_ref.rollout.agent.default_agent_loop=web_tool_agent \
    actor_rollout_ref.rollout.agent.num_workers=4 \
    actor_rollout_ref.rollout.agent.max_concurrent_samples_per_gpu=24 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    "reward.custom_reward_function.path=${VERL_ROOT}/WebOSWorld/webgym_rl/reward_fn_webgym_rl.py" \
    reward.custom_reward_function.name=compute_score_webgym_rl \
    +reward.custom_reward_function.reward_kwargs.format_reward_alpha=0.0 \
    +reward.custom_reward_function.reward_kwargs.format_reward_tau=2.0 \
    +reward.custom_reward_function.reward_kwargs.format_reward_gate_by_env_score=False \
    +reward.custom_reward_function.reward_kwargs.llm_judge_enable=false \
    +reward.custom_reward_function.reward_kwargs.llm_judge_only_zerogroup=true \
    +reward.custom_reward_function.reward_kwargs.llm_judge_model=gpt-5.4-mini \
    +reward.custom_reward_function.reward_kwargs.llm_judge_reasoning_effort=high \
    +reward.custom_reward_function.reward_kwargs.llm_judge_image_detail=auto \
    +reward.custom_reward_function.reward_kwargs.llm_judge_timeout_seconds=300 \
    +reward.custom_reward_function.reward_kwargs.llm_judge_max_concurrency=6 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=HPT_smoke \
    "trainer.experiment_name=${WEBGYM_EXPERIMENT_NAME}" \
    "trainer.default_local_dir=${VERL_ROOT}/checkpoints/HPT_smoke/${WEBGYM_EXPERIMENT_NAME}" \
    trainer.val_before_train=False \
    trainer.save_freq=5 \
    trainer.test_freq=-1 \
    trainer.resume_mode=disable \
    trainer.max_actor_ckpt_to_keep=3 \
    "trainer.rollout_data_dir=${ROLLOUT_DATA_DIR}" \
    +ray_kwargs.ray_init.object_store_memory=320000000000 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=4 \
    rollout.nnodes=1 \
    rollout.n_gpus_per_node=4 \
    rollout.total_rollout_steps=50 \
    trainer.total_training_steps=50 \
    trainer.total_epochs=100 \
    "${HPT_ASYNC_ARGS[@]}" \
    "$@"
