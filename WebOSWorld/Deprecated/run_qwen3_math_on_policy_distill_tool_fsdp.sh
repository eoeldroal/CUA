#!/usr/bin/env bash
set -xeuo pipefail

cd /NHNHOME/OSWorld
QWEN3_4B_PATH="${QWEN3_4B_PATH:-/NHNHOME/OSWorld/checkpoints/Qwen3-4B}"
QWEN3_32B_PATH="${QWEN3_32B_PATH:-/NHNHOME/OSWorld/checkpoints/Qwen3-32B}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Baseline for comparison with async SKD:
# keep the same Qwen3 math tool setup and teacher distillation loss,
# but remove teacher-in-the-loop chunk verification/replacement.

SGLANG_NUMA_BIND_V2=0 \
SGLANG_ENABLE_TORCH_INFERENCE_MODE=1 \
HYDRA_FULL_ERROR=1 \
"${PYTHON_BIN}" -m verl.trainer.main_ppo \
    model_engine=veomni \
    "data.train_files=['/NHNHOME/OSWorld/data/nemotron_cascade_rl_math_multiturn_w_tool/train.parquet']" \
    "data.val_files=['/NHNHOME/OSWorld/data/aime-2024.parquet','/NHNHOME/OSWorld/data/math500/test.parquet']" \
    data.val_batch_size=64 \
    data.return_raw_chat=True \
    data.train_batch_size=32 \
    data.max_prompt_length=1024 \
    data.max_response_length=12288 \
    data.filter_overlong_prompts=True \
    data.filter_overlong_prompts_workers=64 \
    data.truncation=error \
    data.shuffle=False \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    actor_rollout_ref.model.path="${QWEN3_4B_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.actor.use_torch_compile=True \
    reward.custom_reward_function.path=/NHNHOME/OSWorld/examples/grpo_trainer/reward_fn_math_verify.py \
    reward.custom_reward_function.name=compute_score_math_verify \
    distillation.enabled=True \
    distillation.n_gpus_per_node=4 \
    distillation.nnodes=1 \
    distillation.teacher_models.teacher_model.model_path="${QWEN3_32B_PATH}" \
    distillation.teacher_models.teacher_model.inference.name=sglang \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1 \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.80 \
    distillation.teacher_models.teacher_model.inference.max_model_len=17409 \
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=17409 \
    distillation.teacher_models.teacher_model.inference.max_num_seqs=512 \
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
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
    actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.max_model_len=17409 \
    actor_rollout_ref.rollout.max_num_batched_tokens=17409 \
    actor_rollout_ref.rollout.max_num_seqs=512 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=triton_attn \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_piecewise_cuda_graph=True \
    actor_rollout_ref.rollout.agent.num_workers=4 \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.top_k=20 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=/NHNHOME/OSWorld/examples/sglang_multiturn/config/tool_config/sandbox_fusion_tool_config.yaml \
    actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.calculate_entropy=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=5120 \
    actor_rollout_ref.actor.veomni.param_offload=True \
    actor_rollout_ref.actor.veomni.optimizer_offload=True \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=4 \
    actor_rollout_ref.actor.veomni.expert_parallel_size=1 \
    'trainer.logger=["console","wandb"]' \
    trainer.project_name=verl_async_skd_qwen3_math_tool_fsdp \
    trainer.experiment_name=qwen3_4b_to_32b_on_policy_kd_tool \
    trainer.default_local_dir=/NHNHOME/OSWorld/checkpoints/verl_async_skd_qwen3_math_tool_fsdp/qwen3_4b_to_32b_on_policy_kd_tool \
    trainer.validation_data_dir=/NHNHOME/OSWorld/checkpoints/verl_async_skd_qwen3_math_tool_fsdp/qwen3_4b_to_32b_on_policy_kd_tool/validation_generations \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.resume_mode=auto \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_epochs=5 \
    +trainer.use_legacy_worker_impl=disable \
    "$@"
