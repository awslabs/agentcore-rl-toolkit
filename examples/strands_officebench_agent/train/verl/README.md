# Training the OfficeBench agent with verl

Train the [OfficeBench agent](../../README.md) with synchronous GRPO on one 8-GPU node, using
Megatron and LoRA on Qwen3.6-27B. `agentcore_agent.yaml` holds the agent loop's settings.

## Install

Install the [verl backend](../../../../src/agentcore_rl_toolkit/backends/verl/README.md#install)
with the [Megatron engine](../../../../src/agentcore_rl_toolkit/backends/verl/README.md#megatron-engine).

## Prepare data

Upload the tasks to S3 as in [step 1](../../README.md#1-preprocess-tasks-upload-to-s3) of the
agent's quick start, then build the training and validation Parquet files from the repository
root:

```bash
PYTHONPATH=examples/strands_officebench_agent python \
  examples/strands_officebench_agent/train/verl/preprocess_officebench.py \
  --s3_input s3://<your-bucket>/officebench/ --out_dir ~/data/officebench
```

Each row holds the agent's payload and a chat-format `prompt` column, which verl's dataloader
needs because the payload carries S3 URIs rather than prompt text.

## Train

Deploy `rl_app.py` as in [step 2](../../README.md#2-deploy) of the agent's quick start, then:

```bash
export AGENT_RUNTIME_ARN=arn:aws:bedrock-agentcore:...:runtime/...
bash examples/strands_officebench_agent/train/verl/megatron_lora_sync_grpo_qwen3.6-27b.sh
```

The script reads the Parquet files from `DATA_DIR` (default `~/data/officebench`) and the model
from `MODEL_PATH` (default `Qwen/Qwen3.6-27B`). It writes validation and rollout dumps to
`val_dumps/` and `rollout_dumps/` beside the script.
