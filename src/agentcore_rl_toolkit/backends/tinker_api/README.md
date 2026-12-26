# Tinker API backend

Train agents on Bedrock AgentCore Runtime using an existing Tinker-compatible
endpoint. The CPU client runs the training loop and a rollout gateway, which
uses the Hugging Face tokenizer and chat template to capture token IDs and
sampling logprobs. Model weights and GPU dependencies stay on the endpoint.
Endpoint provisioning and deployment are managed separately.

The loop uses LoRA, centered episode rewards (`r - mean(group)`), and Tinker
`importance_sampling` loss, following the
[tinker-cookbook RL recipe](https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/recipes/rl_loop.py).
Each batch collects concurrent rollouts, performs one optimizer update when
there is a training signal, and synchronizes sampling weights before continuing.
There is no standard-deviation normalization or ratio clipping.

## Install

From a toolkit checkout:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[tinker_api]' datasets wandb
```

The backend extra includes rollout clients and the gateway. `datasets` is used to prepare
the math example; `wandb` enables optional logging.

> **SkyRL:** Replace `.[tinker_api]` with `.[tinker_skyrl]` to use
> SDK 0.24.1. The tested SkyRL version does not return `sample_sequence_ids`,
> which SDK 0.30.1 requires. The two extras are mutually exclusive and share the
> same training loop.

## Connect an endpoint

For the official Tinker service, export the API key in the client's environment:

```bash
export TINKER_API_KEY='YOUR_TINKER_API_KEY'
```

Set these fields in the example config:

```json
{
  "endpoint": "https://tinker.thinkingmachines.dev/services/tinker-prod",
  "base_model": "Qwen/Qwen3.5-4B",
  "tokenizer": "Qwen/Qwen3.5-4B"
}
```

For a self-hosted service such as SkyRL, use its endpoint URL and model
identifier instead:

```json
{
  "endpoint": "http://GPU_NODE_PRIVATE_IP:18080",
  "base_model": "/models/Qwen3.5-4B",
  "tokenizer": "Qwen/Qwen3.5-4B",
  "loss_weights": true
}
```

`loss_weights` sends each datum's generated-token mask as per-token `weights`.
SkyRL uses them as its loss mask; without them, SkyRL's rollout-vs-training
logprob, importance-ratio and entropy metrics also average over prompt and tool
tokens, and its KL and entropy loss terms (off by default) would too. The policy
loss is unchanged either way. Leave it unset for the official Tinker service,
whose RL losses take only `target_tokens`, `logprobs` and `advantages`.

Use the model identifier returned by `ServiceClient.get_server_capabilities()`.
A server-side model path does not need to exist on the client; the client
downloads only the matching tokenizer and chat template. When `TINKER_API_KEY`
is unset or empty, the client uses `tml-dummy` for unauthenticated endpoints.
Keep real keys out of the JSON config, which is logged to W&B.

The AgentCore runtime must reach the client's gateway through its VPC. The
client needs access to the Tinker endpoint and AWS APIs. The endpoint must
support the client's Tinker SDK version, LoRA training, token sampling with
logprobs, sampler weight synchronization, and checkpoints.

## Run the math example

To sample on different hardware from training (for example Trn2), configure
the SkyRL endpoint as described in the [external sampling guide](skyrl/serving/README.md);
this recipe and its config are unchanged.

Deploy one of the [math test agents](../../../../tests/runtime/agents/math/README.md).
The [example config](examples/math_agent/config.json.example) runs GSM8K
training with Qwen3.5-4B, thinking disabled, held-out evaluation, and periodic
checkpoints.

```bash
cd src/agentcore_rl_toolkit/backends/tinker_api/examples/math_agent
python prepare_data.py gsm8k-train.jsonl
python prepare_data.py gsm8k-test.jsonl --split test
cp config.json.example config.json
```

Fill in the endpoint, runtime ARN, gateway address, dataset paths, and
output directory in `config.json`, then run:

```bash
python -m agentcore_rl_toolkit.backends.tinker_api.train config.json
```

Each dataset row is an agent invocation payload, for example
`{"prompt": "What is 7 + 5?", "answer": "12"}`. The agent returns a finite scalar
`reward`. Failed rollouts with captured training tokens receive zero reward;
rollouts with no training tokens are excluded from scoring and training.
Groups with no reward variation are skipped.

`rollout_concurrency` optionally limits the number of active training agents without
changing `batch_size * group_size`, rollout grouping, or the single synchronous
policy update. Its default (`null`) launches the whole batch concurrently.
`evaluation_batch_size` is a rolling concurrency limit: each completed evaluation
agent immediately frees a slot for another task, without waiting for a batch's
slowest agent.

The output directory contains rollout records, metrics, evaluation results
when enabled, and checkpoint paths on the endpoint. Set `wandb_project` to
publish metrics to W&B. Use `--log-level DEBUG` for detailed client logs.

To use MLflow instead, install `mlflow-skinny` and set `"metrics_backend": "mlflow"`
in the JSON config. Set `MLFLOW_TRACKING_URI` and optionally `MLFLOW_EXPERIMENT_ID`
(default `0`) in the environment. Each training run records numeric training and
evaluation metrics at their training steps and saves the latest checkpoint path
and optimizer step count as run tags. Missing evaluation scores are omitted.

Omitting `metrics_backend` preserves the existing `wandb_project` behavior.
Use `"wandb"` to require a W&B project or `"none"` to turn off external tracking
without disabling local output.
