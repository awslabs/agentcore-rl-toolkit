#!/usr/bin/env bash
# Step 5: GRPO training with slime on one 8-GPU node, inside the slime container.
#   PREOPEN=1 bash 05_train.sh   # look-ahead pre-open on (LookaheadDataSource + sandbox_preopen)
#   PREOPEN=0 bash 05_train.sh   # baseline: every rollout starts its sandbox on demand
# Output: $WORK_DIR/runs/<RUN_TAG>_<timestamp>/{agentcore.yaml,train.log,ckpt/}
# This script stops any running Ray cluster and SGLang servers on the node.
source "$(dirname "$0")/common.sh"
require WORK_DIR AWS_REGION SLIME_DIR MEGATRON_DIR MODEL_ARGS_SCRIPT HF_CHECKPOINT REF_CHECKPOINT \
  GATEWAY_HOST GATEWAY_PORT NUM_ROLLOUT ROLLOUT_BATCH_SIZE N_SAMPLES_PER_PROMPT MAX_ROLLOUT_TIME TPS_LIMIT \
  CONTEXT_LENGTH MAX_RESPONSE_LEN LOOKAHEAD_BATCHES MAX_PREOPENED
PREOPEN="${PREOPEN:-1}"
RUN_TAG="${RUN_TAG:-$([ "$PREOPEN" = 1 ] && echo preopen || echo baseline)}"
ACTOR_GPUS="${ACTOR_GPUS:-4}"
ROLLOUT_GPUS="${ROLLOUT_GPUS:-4}"
SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.7}"
RUN_EVAL="${RUN_EVAL:-1}"
DATA="$WORK_DIR/data"
[ -s "$DATA/train.jsonl" ] || { echo "$DATA/train.jsonl is missing or empty; run 04_build_data.sh." >&2; exit 2; }
if [ "$RUN_EVAL" = 1 ] && [ ! -s "$DATA/test.jsonl" ]; then
  echo "$DATA/test.jsonl is missing or empty; run 04_build_data.sh or set RUN_EVAL=0." >&2
  exit 2
fi

RUN_DIR="$WORK_DIR/runs/${RUN_TAG}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
HARNESS_ARN=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['harness_arn'])" "$MANIFEST")

cat > "$RUN_DIR/agentcore.yaml" <<EOF
rollout_session_backend:
  backend: agentcore_rl_toolkit.rollout_session.agentcore_http_session.AgentCoreHttpSession
  agentcore_runtime_arn: "$HARNESS_ARN"
gateway_host: "$GATEWAY_HOST"
gateway_port: $GATEWAY_PORT
max_rollout_time: $MAX_ROLLOUT_TIME
tps_limit: $TPS_LIMIT
EOF
if [ -n "${CHAT_TEMPLATE_KWARGS:-}" ]; then
  echo "chat_template_kwargs: $CHAT_TEMPLATE_KWARGS" >> "$RUN_DIR/agentcore.yaml"
fi
DATA_SOURCE=()
if [ "$PREOPEN" = 1 ]; then
  cat >> "$RUN_DIR/agentcore.yaml" <<EOF
sandbox_preopen:
  runtime_arn_path: task.runtime_arn
  lookahead_batches: $LOOKAHEAD_BATCHES
  max_preopened: $MAX_PREOPENED
  # A session claimed after waiting unclaimed must still outlive its rollout: the agent's
  # capped timeout plus the task's verifier timeout, plus a margin for setup and upload.
  rollout_budget_paths: [task.agent_timeout, task.verifier_timeout]
  rollout_budget_s: 300
EOF
  DATA_SOURCE=(--data-source-path agentcore_rl_toolkit.backends.slime.integration.lookahead.LookaheadDataSource)
fi
EVAL_ARGS=(--skip-eval-before-train)
if [ "$RUN_EVAL" = 1 ]; then
  # slime evaluates when the rollout id reaches a multiple of the interval: once, after the last step.
  EVAL_ARGS+=(--eval-prompt-data test "$DATA/test.jsonl" --n-samples-per-eval-prompt 1 --eval-interval "$NUM_ROLLOUT")
fi
echo "Run: $RUN_DIR (PREOPEN=$PREOPEN)"
cat "$RUN_DIR/agentcore.yaml"

pkill -9 sglang 2>/dev/null || true
ray stop --force >/dev/null 2>&1 || true
sleep 3
export PYTHONUNBUFFERED=1 AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION"
ray start --head --node-ip-address 127.0.0.1 --num-gpus $((ACTOR_GPUS + ROLLOUT_GPUS)) \
  --disable-usage-stats --dashboard-port=8265 >/dev/null
trap 'ray stop --force >/dev/null 2>&1; pkill -9 sglang 2>/dev/null || true' EXIT

# shellcheck source=/dev/null
source "$MODEL_ARGS_SCRIPT"   # defines MODEL_ARGS for the model architecture
RUNTIME_ENV_JSON="{\"env_vars\": {\"PYTHONPATH\": \"$MEGATRON_DIR:$SLIME_DIR\", \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\", \
\"AWS_REGION\": \"$AWS_REGION\", \"AWS_DEFAULT_REGION\": \"$AWS_REGION\"}}"

ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="$RUNTIME_ENV_JSON" \
  -- python3 "$SLIME_DIR/train.py" \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$HF_CHECKPOINT" --ref-load "$REF_CHECKPOINT" --load "$REF_CHECKPOINT" \
  --save "$RUN_DIR/ckpt" --save-interval 1000 \
  --prompt-data "$DATA/train.jsonl" --input-key prompt --label-key label --metadata-key metadata \
  --apply-chat-template --rollout-shuffle \
  "${EVAL_ARGS[@]}" \
  --num-rollout "$NUM_ROLLOUT" --rollout-batch-size "$ROLLOUT_BATCH_SIZE" \
  --n-samples-per-prompt "$N_SAMPLES_PER_PROMPT" --global-batch-size $((ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT)) \
  --num-steps-per-rollout 1 \
  --rollout-max-response-len "$MAX_RESPONSE_LEN" --rollout-temperature 1.0 --eval-temperature 0.7 \
  --sglang-context-length "$CONTEXT_LENGTH" --max-tokens-per-gpu "$CONTEXT_LENGTH" --use-dynamic-batch-size \
  --actor-num-nodes 1 --actor-num-gpus-per-node "$ACTOR_GPUS" \
  --rollout-num-gpus "$ROLLOUT_GPUS" --rollout-num-gpus-per-engine 2 \
  --tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --sglang-mem-fraction-static "$SGLANG_MEM_FRACTION" \
  --advantage-estimator grpo --use-kl-loss --kl-loss-coef 0.00 --kl-loss-type low_var_kl --entropy-coef 0.00 \
  --eps-clip 0.2 --eps-clip-high 0.28 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 \
  --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32 --attention-dropout 0.0 --hidden-dropout 0.0 \
  --attention-backend flash \
  --custom-generate-function-path agentcore_rl_toolkit.backends.slime.integration.rollout.generate \
  --custom-reward-post-process-path agentcore_rl_toolkit.backends.slime.integration.rewards.normalize_episode_rewards \
  "${DATA_SOURCE[@]}" \
  --custom-config-path "$RUN_DIR/agentcore.yaml" \
  2>&1 | tee "$RUN_DIR/train.log"
echo "Log: $RUN_DIR/train.log"
