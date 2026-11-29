# Training the search agents with verl

## HSCodeComp

The recipe trains Qwen3.6-27B with synchronous GRPO and FSDP2 LoRA; training and vLLM sampling share the GPUs. It
targets three p5 nodes with eight GPUs each.

Training uses generated tasks: a product listing derived from a CBP CROSS ruling, with the ruling's code as the
answer. Each generated task withholds its source ruling from all tools.

### Setup

Install the root package's verl environment on every Ray node, using Python 3.12:

```bash
uv sync --python 3.12 --extra verl
```

Deploy the HSCodeComp agent ([Deploy](../../README.md#deploy)) in a VPC that reaches the rollout gateway ports on
every Ray node; see
[rollout networking](../../../../src/agentcore_rl_toolkit/backends/verl/README.md#rollouts-and-trajectory-capture).

### Data

Supply training and validation Parquet files with `task_id` and `payload` columns. The payload is the
[entrypoint's request](../../src/search_agent/hscodecomp/models.py) without `_config`:

```json
{
  "task_id": "T230286",
  "payload": {
    "question": "Given product information, you are required to classify the following product ...",
    "gold": "6104622011",
    "withhold": ["230286"]
  }
}
```

`withhold` lists the records the agent must not see (the task's source ruling), matched in URLs, search results and
ruling numbers; validation tasks from HSCodeComp withhold nothing. Test tasks for `evaluate.py --tasks` are a JSONL
file of the same payloads, one per line, with `task_id`.

### Run

With the training environment active on the Ray head, from the repository root:

```bash
export TRAIN_DATA_PATH=/path/to/train.parquet
export VAL_DATA_PATH=/path/to/val.parquet
export AGENT_RUNTIME_ARN=arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/AGENT
export CHECKPOINT_DIR=/path/to/checkpoints
bash examples/strands_search_agent/train/verl/hscodecomp/fsdp_lora_sync_grpo_qwen3.6-27b.sh
```

The recipe is one stage from Qwen3.6-27B with one setting throughout:
- GRPO with thinking off, LoRA r32.
- 64 tasks × 8 rollouts per step, in one update.
- Group-normalized advantages; the loss is summed over each trajectory's tokens and averaged over trajectories.
- KL 0.03 (`low_var_kl`) to the base model.
- lr 2.5e-5, with a cosine decay to 2.5e-6 over 35 steps.
- Groups whose rollouts all get the same reward are replaced by new ones.

Validation runs every 5 steps (8 attempts per task), and the checkpoint is the step with the best validation score:
step 10. Rollout settings are in [`hscodecomp/agentcore_agent.yaml`](hscodecomp/agentcore_agent.yaml). Append Hydra
`key=value` arguments to override training settings.

On 3 nodes of 8 H100, a step takes 16 to 24 minutes. Rollouts take about 80% of that time.

Accuracy on the test tasks (avg@4), with the same tools:

| Model | 10 digits |
|---|---|
| Qwen3.6-27B | 69.9% |
| Qwen3.6-27B + this recipe (step 10) | 85.0% |
| Claude Opus 5 | 89.0% |

### Evaluate a checkpoint

Export its LoRA adapter (PEFT format, in `MERGED_DIR/lora_adapter`):

```bash
python -m verl.model_merger merge --backend fsdp \
  --local_dir $CHECKPOINT_DIR/global_step_10/actor --target_dir MERGED_DIR
```

Serve it with vLLM on a host in the runtime's VPC (a security group that admits only the runtime's security group on
port 8000), then run `evaluate.py` from `examples/strands_search_agent` on the test tasks with thinking off:

```bash
vllm serve Qwen/Qwen3.6-27B --port 8000 --tensor-parallel-size 2 --max-model-len 131072 --language-model-only \
  --enable-lora --max-lora-rank 32 --lora-modules hscodecomp_lora=MERGED_DIR/lora_adapter \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3

python evaluate.py --tasks /path/to/test.jsonl --repeats 4 --exp_id test_rl \
  --base_url http://VLLM_HOST:8000/v1 --model_id hscodecomp_lora \
  --sampling_params '{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
```
