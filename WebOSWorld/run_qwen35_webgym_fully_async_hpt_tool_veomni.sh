#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="${VERL_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${VERL_ROOT}"

RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
ROLLOUT_DATA_DIR="${ROLLOUT_DATA_DIR:-${VERL_ROOT}/logs/rollout_data/qwen35_webgym_fully_async_hpt_tool_veomni_${RUN_TIMESTAMP}}"
VERL_ROLLOUT_TRACE="${VERL_ROLLOUT_TRACE:-1}"
VERL_ROLLOUT_TRACE_QWENVL_DEBUG="${VERL_ROLLOUT_TRACE_QWENVL_DEBUG:-1}"
ROLLOUT_GPU_UTIL_LOG="${ROLLOUT_GPU_UTIL_LOG:-${ROLLOUT_DATA_DIR}/gpu_util_1s.csv}"
# HPT input is one prompt-level parquet dataset. Each row is still an RL prompt
# row and carries tau_messages for SFT fallback routing.
WEBGYM_HPT_DATASET_DIR="${WEBGYM_HPT_DATASET_DIR:-${VERL_ROOT}/data/webgym_hpt_tau_pr451_457_rows_444_tau}"
WEBGYM_HPT_TRAIN_FILE="${WEBGYM_HPT_TRAIN_FILE:-${WEBGYM_HPT_DATASET_DIR}/train.parquet}"
# FullyAsyncRollouter constructs a validation dataset during startup even when
# validation is disabled below. Point it at train by default so the tau-star
# HPT dataset can remain train-only.
WEBGYM_HPT_VAL_FILE="${WEBGYM_HPT_VAL_FILE:-${WEBGYM_HPT_TRAIN_FILE}}"
WEBGYM_TOOL_CONFIG_PATH="${WEBGYM_TOOL_CONFIG_PATH:-${VERL_ROOT}/WebOSWorld/config/tool_config/webgym_rl_tool_config.yaml}"
WEBGYM_SYSTEM_PROMPT_PATH="${WEBGYM_SYSTEM_PROMPT_PATH:-${VERL_ROOT}/WebOSWorld/webgym_rl/system_prompt_webgym_rl_action_named.txt}"
WEBGYM_INITIAL_MODEL_PATH="${WEBGYM_INITIAL_MODEL_PATH:-Qwen/Qwen3.5-9B}"
WEBGYM_EXPERIMENT_NAME="${WEBGYM_EXPERIMENT_NAME:-qwen35_9b_hpt_pr451_457_rows_444_tau_v1}"
# HPT wraps the base policy objective. Keep this as a regular veRL loss mode
# such as vanilla/cispo/gspo; do not use an HPT-specific loss_mode value.
# The v1 draft defaults to vanilla because HPT prompt-equal aggregation needs a
# token-objective adapter. CISPO/GSPO should be enabled only after such adapters
# exist, not by replacing this with an HPT-specific loss mode.
HPT_BASE_POLICY_LOSS_MODE="${HPT_BASE_POLICY_LOSS_MODE:-vanilla}"

HPT_ALGORITHM_ARGS=(
    # Same high-level advantage family as the regular RL launcher. RL rows keep
    # GRPO group advantages over rollout.n samples; SFT rows are represented as
    # singleton groups with pseudo reward beta by HptBatchAssembler.
    algorithm.adv_estimator=grpo

    # HPT v1 keeps the beta/pseudo-reward scale explicit. GRPO std normalization
    # can make singleton or very small routed groups hard to reason about.
    algorithm.norm_adv_by_std_in_grpo=False

    # Keep reward-side KL off. The regular RL launcher also disables reward KL,
    # and HPT adds its own mixed RL/SFT objective semantics on the actor side.
    algorithm.use_kl_in_reward=False
)

HPT_ROLLOUT_CORRECTION_ARGS=(
    # Keep veRL rollout correction neutral in HPT v1.
    # HPT handles rollout_log_probs itself; veRL bypass/IS/RS would either
    # rewrite the base loss mode or inspect dummy SFT rollout_log_probs.
    algorithm.rollout_correction.bypass_mode=False
    algorithm.rollout_correction.rollout_is=null
    algorithm.rollout_correction.rollout_rs=null
)

HPT_CONFIG_ARGS=(
    # Keep the launcher focused: all base HPT defaults live in async_hpt config.
    # This script turns HPT on and points the tau* lookup at the same prompt-level
    # train parquet used by the RL dataloader. tau_messages may be null per row;
    # missing coverage is logged and falls back to the generated RL group.
    #
    # Expected config defaults include:
    #   gamma=0.0, beta=1.0, alpha=1.0
    #   loss_aggregation=prompt_equal
    #   rl_old_logprob_source=rollout
    #   success_score_key=web_osgym_env_reward_score
    #   success_threshold=0.0
    #   fail_on_missing_tau=false
    async_hpt.enabled=True
    async_hpt.gamma=0.0
    "async_hpt.tau_dataset_path=${WEBGYM_HPT_TRAIN_FILE}"
    async_hpt.tau_messages_key=tau_messages
    async_hpt.trajectory_scheduler.enabled=True
)

HPT_INHERITED_SAMPLE_SHAPE_ARGS=(
    # Unchanged from the regular fully-async RL launcher.
    #
    # It is still called out because HPT v1 relies on this inherited shape:
    # one RolloutSample is one prompt repeated rollout.n times. Async throughput
    # comes from multiple in-flight RolloutSamples, not from mixing prompts
    # inside one RolloutSample.
    data.gen_batch_size=1
)

HPT_ACTOR_ARGS=(
    # Changed from the regular RL launcher's cispo default. In HPT, this remains
    # the base policy token objective selected by veRL; the HPT wrapper handles
    # RL/SFT branch behavior around it.
    "actor_rollout_ref.actor.policy_loss.loss_mode=${HPT_BASE_POLICY_LOSS_MODE}"

    # The regular RL launcher has actor KL enabled. HPT v1 disables it so the
    # first implementation has a single actor objective: RL PPO-style rows plus
    # SFT detach-reference rows under prompt_equal aggregation. Add KL back only
    # after it is made HPT-aware in aggregation and monitoring.
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.kl_loss_coef=0.0
    actor_rollout_ref.actor.kl_loss_type=low_var_kl

    # Keep entropy explicit and neutral for the same reason as KL: avoid another
    # token-level term whose scale is not part of the HPT prompt_equal contract.
    actor_rollout_ref.actor.entropy_coeff=0

    # This remains for non-HPT veRL compatibility. HPT policy loss must not add
    # prompt_equal here; prompt_equal is controlled by async_hpt.loss_aggregation.
    actor_rollout_ref.actor.loss_agg_mode=token-mean

    # The regular RL launcher used CISPO-style asymmetric clipping
    # (low=10, high=0.2). HPT v1 defaults to vanilla PPO clipping around the base
    # loss, so keep the range symmetric and easy to inspect.
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.2
)

HPT_ROLLOUT_GROUP_ARGS=(
    # Same numeric value as the regular RL launcher, but HPT gives it a stricter
    # interpretation: one RolloutSample is one prompt with rollout.n candidate
    # trajectories. HptRolloutGate computes the prompt-level success probability
    # over this group before deciding RL vs SFT routing.
    actor_rollout_ref.rollout.n=6
)

HPT_ROLLOUT_LOGPROB_ARGS=(
    # Same setting as the regular RL launcher, but mandatory for HPT. RL rows use
    # rollout-time log probs as the old/reference policy anchor; SFT rows carry a
    # dummy tensor for schema only and the HPT wrapper ignores it via hpt_is_sft.
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=38401
)

HPT_TRAINER_ARGS=(
    # Separate project/checkpoint namespace from the regular RL launcher so HPT
    # draft runs cannot overwrite or resume from plain RL artifacts by accident.
    trainer.project_name=HPT_main
    "trainer.experiment_name=${WEBGYM_EXPERIMENT_NAME}"
    "trainer.default_local_dir=${VERL_ROOT}/checkpoints/HPT_main/${WEBGYM_EXPERIMENT_NAME}"
)

HPT_ASYNC_ARGS=(
    async_training.staleness_threshold=1.0
    async_training.trigger_parameter_sync_step=4
    async_training.require_batches=1

    # Decouple rollout supply from trainer backlog. With rollout.n=6 this keeps
    # up to 16 prompt groups in flight while allowing 32 completed prompt groups
    # to wait for learner consumption.
    async_training.max_inflight_prompt_groups=16
    async_training.max_completed_prompt_groups=32

    # Keep sync-induced generation aborts recoverable. Recovered chunks still
    # assemble into the same prompt-level HPT RolloutSample contract.
    async_training.partial_rollout=True

    async_training.use_trainer_do_validate=False
)

rollout_trace_enabled_for_launcher() {
    case "${VERL_ROLLOUT_TRACE}" in
        "" | 0 | false | False | FALSE | no | No | NO | off | Off | OFF)
            return 1
            ;;
        *)
            return 0
            ;;
    esac
}

if rollout_trace_enabled_for_launcher; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        mkdir -p "$(dirname "${ROLLOUT_GPU_UTIL_LOG}")"
        echo "[rollout_trace] writing GPU util samples to ${ROLLOUT_GPU_UTIL_LOG}" >&2
        (
            set +x
            while true; do
                nvidia-smi \
                    --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw \
                    --format=csv,noheader,nounits || true
                sleep 1
            done
        ) >"${ROLLOUT_GPU_UTIL_LOG}" 2>&1 &
        ROLLOUT_GPU_UTIL_PID=$!
        trap 'kill "${ROLLOUT_GPU_UTIL_PID}" 2>/dev/null || true' EXIT
    else
        echo "[rollout_trace] nvidia-smi not found; GPU util sampling disabled" >&2
    fi
fi

SGLANG_NUMA_BIND_V2=0 \
SGLANG_ENABLE_TORCH_INFERENCE_MODE=1 \
HYDRA_FULL_ERROR=1 \
VERL_ROLLOUT_TRACE="${VERL_ROLLOUT_TRACE}" \
VERL_ROLLOUT_TRACE_QWENVL_DEBUG="${VERL_ROLLOUT_TRACE_QWENVL_DEBUG}" \
WEB_OSGYM_UNIT_TRACE=1 \
WEB_OSGYM_TOOL_TRACE_DIR="${ROLLOUT_DATA_DIR}" \
python -m verl.experimental.fully_async_policy.fully_async_main \
    model_engine=veomni \
    "data.train_files=['${WEBGYM_HPT_TRAIN_FILE}']" \
    "data.val_files=['${WEBGYM_HPT_VAL_FILE}']" \
    data.prompt_key=prompt \
    data.truncation=error \
    data.max_prompt_length=3072 \
    data.max_response_length=51200 \
    data.filter_overlong_prompts=False \
    data.filter_overlong_prompts_workers=64 \
    data.train_batch_size=0 \
    "${HPT_INHERITED_SAMPLE_SHAPE_ARGS[@]}" \
    data.return_raw_chat=True \
    data.shuffle=True \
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
    actor_rollout_ref.actor.optim.total_training_steps=1000 \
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
    "${HPT_ROLLOUT_GROUP_ARGS[@]}" \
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
    actor_rollout_ref.rollout.val_kwargs.n=6 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=36 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=36 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_response_tokens=4096 \
    actor_rollout_ref.rollout.multi_turn.max_parallel_calls=5 \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=${WEBGYM_TOOL_CONFIG_PATH}" \
    "actor_rollout_ref.rollout.multi_turn.system_prompt_path=${WEBGYM_SYSTEM_PROMPT_PATH}" \
    actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
    actor_rollout_ref.rollout.agent.default_agent_loop=web_tool_agent \
    actor_rollout_ref.rollout.agent.num_workers=8 \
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
    'trainer.logger=["console","wandb"]' \
    "${HPT_TRAINER_ARGS[@]}" \
    trainer.val_before_train=False \
    trainer.save_freq=5 \
    trainer.test_freq=-1 \
    trainer.resume_mode=resume_path \
    "trainer.resume_from_path=${VERL_ROOT}/checkpoints/HPT_main/${WEBGYM_EXPERIMENT_NAME}/global_step_25" \
    trainer.max_actor_ckpt_to_keep=3 \
    "trainer.rollout_data_dir=${ROLLOUT_DATA_DIR}" \
    +ray_kwargs.ray_init.object_store_memory=320000000000 \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=4 \
    rollout.nnodes=1 \
    rollout.n_gpus_per_node=4 \
    rollout.total_rollout_steps=1000 \
    trainer.total_training_steps=1000 \
    trainer.total_epochs=100 \
    "${HPT_ASYNC_ARGS[@]}" \
    "$@"
