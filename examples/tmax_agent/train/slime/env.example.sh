# shellcheck shell=bash
# Settings for the slime recipe. Copy to env.sh, fill in, and every step script sources it:
#   cp examples/tmax_agent/train/slime/env.example.sh examples/tmax_agent/train/slime/env.sh
# Paths may be absolute or relative to the repository root.

# --- AWS deployment (steps 1-3, 7) -------------------------------------------
export TMAX_CONFIG=/path/to/config.toml   # filled-in copy of examples/tmax_agent/config.example.toml
export WORK_DIR=/path/to/tmax-work        # downloads, manifest, datasets and runs go here
export AWS_REGION=us-east-2               # the region in TMAX_CONFIG

# Task selection: one subset file per split (see examples/tmax_agent/subsets/).
export SUBSET_TRAIN=examples/tmax_agent/subsets/terminal-bench-2-microvm-train.json
export SUBSET_TEST=examples/tmax_agent/subsets/terminal-bench-2-microvm-test.json

export PREPARE_JOBS=8                     # task images built at once (step 2)
export DEPLOY_JOBS=4                      # task Runtimes deployed at once (step 3)

# --- Dataset (step 4) --------------------------------------------------------
# Cap each training task's agent time budget (seconds). A synchronous GRPO step waits for
# its slowest rollout, so uncapped Terminal-Bench 2.0 tasks (up to 3600 s) set the step time.
# 0 keeps every task's own timeout. Test rows always keep their own timeout.
export AGENT_TIMEOUT_CAP=450
# Agent turns per training rollout (0 = the harness default, 64). Test rows keep the default.
export MAX_STEPS=30
# Training tasks to leave out, space-separated. query-optimize's verifier outlasts the agent budget,
# so its rollouts set the step time and score 0.
export EXCLUDE_TRAIN="query-optimize"

# --- Training (steps 5-6; run inside the slime container) --------------------
export SLIME_DIR=/root/slime
export MEGATRON_DIR=/root/Megatron-LM
export MODEL_ARGS_SCRIPT=/root/slime/scripts/models/qwen3-4B.sh
export HF_CHECKPOINT=/path/to/Qwen3-4B                   # Hugging Face weights and tokenizer
export REF_CHECKPOINT=/path/to/Qwen3-4B_torch_dist       # Megatron torch_dist checkpoint

# The harness reaches the rollout gateway on this host: a private IP in the Runtime's VPC.
# The host security group must allow GATEWAY_PORT from the harness security group.
export GATEWAY_HOST=10.0.0.10
export GATEWAY_PORT=18200

export NUM_ROLLOUT=7            # slime resumes after the base checkpoint's iteration 0: 7 runs steps 1-6
export ROLLOUT_BATCH_SIZE=8     # prompts per step
export N_SAMPLES_PER_PROMPT=4   # rollouts per prompt; a step starts ROLLOUT_BATCH_SIZE x N_SAMPLES_PER_PROMPT sandboxes
# Seconds before the trainer abandons one rollout. Must exceed agent + verifier time: test rows keep
# their own timeouts (Terminal-Bench 2.0: up to 3600 s each), training rows use AGENT_TIMEOUT_CAP.
export MAX_ROLLOUT_TIME=7500
export TPS_LIMIT=10             # new sessions per second, shared by on-demand and pre-opened starts
export CONTEXT_LENGTH=16384
export MAX_RESPONSE_LEN=2048    # tokens per model call
# GPU memory. On 44-48 GB GPUs, 16384 and 0.7 can run out of memory in training (one long
# sequence) or in the weight sync to SGLang; 12288 and 0.6 fit.
export SGLANG_MEM_FRACTION=0.7  # share of each rollout GPU that SGLang reserves (default 0.7)
# Gateway chat-template kwargs (YAML). Qwen3's thinking can fill MAX_RESPONSE_LEN before the
# agent's command, which the harness counts as a format error. Empty = template default.
export CHAT_TEMPLATE_KWARGS="{enable_thinking: false}"

# Pre-open (designs/sandbox_lookahead_preopen.md). Step 5 reads PREOPEN per run.
export LOOKAHEAD_BATCHES=1
export MAX_PREOPENED=128
