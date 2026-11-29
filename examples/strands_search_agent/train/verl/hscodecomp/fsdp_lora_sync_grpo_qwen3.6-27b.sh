#!/bin/bash
# GRPO on generated HSCodeComp tasks with rollouts on Bedrock AgentCore Runtime, using verl's stock main_ppo
# entrypoint (v1 trainer), the agentcore_agent loop, and the FSDP2 engine with LoRA. Groups whose rollouts all get the
# same reward (no learning signal) are filtered out and replaced by new ones. Thinking is off; trajectories are capped
# at 32K tokens (99% of Qwen3.6-27B's no-thinking HSCodeComp episodes fit); validation samples as the HSCodeComp
# evaluation of Qwen3.6-27B did, and so do the training rollouts (the model's generation_config: temperature 1.0,
# top_p 0.95, top_k 20). One stage from the base model, one setting throughout: LoRA r32, lr 2.5e-5 decayed by a
# cosine schedule to 2.5e-6 over 35 steps, KL 0.03 (low_var_kl to the base), 64 groups of 8 rollouts per step in one
# update, group-normalized advantages, and the loss summed over each trajectory's tokens and averaged over
# trajectories. Validation (8 attempts per task) every 5 steps selects the checkpoint. One agent-loop worker (and its
# rollout gateway) per node.

set -euo pipefail
: "${TRAIN_DATA_PATH:?Set the generated HSCodeComp training Parquet path}"
: "${VAL_DATA_PATH:?Set the HSCodeComp validation Parquet path}"
: "${AGENT_RUNTIME_ARN:?Set the HSCodeComp Runtime ARN}"
: "${CHECKPOINT_DIR:?Set a checkpoint directory}"

export HYDRA_FULL_ERROR=1
export VERL_USE_EXTERNAL_MODULES=agentcore_rl_toolkit.backends.verl.trainer

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
AGENT_LOOP_CONFIG=$SCRIPT_DIR/agentcore_agent.yaml

train_files="['$TRAIN_DATA_PATH']"
test_files="['$VAL_DATA_PATH']"

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3.6-27B}

MAX_CONTEXT_LENGTH=${MAX_CONTEXT_LENGTH:-32768}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
MAX_RESPONSE_LENGTH=$MAX_CONTEXT_LENGTH

SP=${SP:-1}                      # Ulysses sequence parallel size of the actor and the reference
ROLLOUT_TP=${ROLLOUT_TP:-2}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-48}
MAX_TOKENS_PER_GPU=$((MAX_CONTEXT_LENGTH * SP))

LORA_RANK=32
LORA_ALPHA=64
LR=${LR:-2.5e-5}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.03}

PROJECT_NAME=${PROJECT_NAME:-agentcore_grpo}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-hscodecomp_qwen3.6_27B_fsdp}
NNODES=${NNODES:-${SLURM_JOB_NUM_NODES:-1}}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-64}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-64}
ROLLOUT_N=${ROLLOUT_N:-8}
TOTAL_STEPS=${TOTAL_STEPS:-35}


python3 -m verl.trainer.main_ppo \
    --config-name ppo_trainer \
    trainer.v1.trainer_mode=agentcore_sync \
    trainer.v1.sampler.sync_refill_failed_groups=True \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=true \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=2.0 \
    ++algorithm.filter_groups.enable=True \
    ++algorithm.filter_groups.metric=reward \
    ++algorithm.filter_groups.max_inflight_gen_batches=2 \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size="$TRAIN_BATCH_SIZE" \
    data.val_batch_size=128 \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.custom_cls.path=pkg://agentcore_rl_toolkit.backends.verl.dataset \
    data.custom_cls.name=PayloadDataset \
    +data.payload_prompt_field=question \
    +data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=$LORA_RANK \
    actor_rollout_ref.model.lora_alpha=$LORA_ALPHA \
    "actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=$LR \
    actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
    actor_rollout_ref.actor.optim.min_lr_ratio=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI_BATCH_SIZE" \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOKENS_PER_GPU \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$SP \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum \
    actor_rollout_ref.actor.checkpoint.save_contents='["model","optimizer","extra"]' \
    ++actor_rollout_ref.actor.checkpoint.save_lora_only=True \
    actor_rollout_ref.ref.strategy=fsdp2 \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=$SP \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_TOKENS_PER_GPU \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.prompt_length=$MAX_PROMPT_LENGTH \
    actor_rollout_ref.rollout.response_length=$MAX_RESPONSE_LENGTH \
    actor_rollout_ref.rollout.max_model_len=$MAX_CONTEXT_LENGTH \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.max_num_seqs=$MAX_NUM_SEQS \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=0.95 \
    actor_rollout_ref.rollout.top_k=20 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP \
    actor_rollout_ref.rollout.data_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.language-model-only=true \
    actor_rollout_ref.rollout.n="$ROLLOUT_N" \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_TOKENS_PER_GPU \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.top_k=20 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.agent.num_workers=${AGENT_WORKERS:-8} \
    actor_rollout_ref.rollout.agent.default_agent_loop=agentcore_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_LOOP_CONFIG" \
    trainer.critic_warmup=0 \
    trainer.default_local_dir="$CHECKPOINT_DIR" \
    trainer.resume_mode=disable \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="$PROJECT_NAME" \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.val_before_train=true \
    trainer.n_gpus_per_node="$GPUS_PER_NODE" \
    trainer.nnodes="$NNODES" \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.total_training_steps="$TOTAL_STEPS" "$@"
