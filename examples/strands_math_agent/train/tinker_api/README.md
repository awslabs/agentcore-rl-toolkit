# Training the math agent with the Tinker API

Train the [GSM8K math agent](../../README.md) with GRPO through a Tinker-compatible endpoint.
The example config trains Qwen3.5-4B with thinking disabled, held-out evaluation, and
periodic checkpoints.

## Install

[Install](../../../../src/agentcore_rl_toolkit/backends/tinker_api/README.md#install) the
Tinker API backend and
[connect an endpoint](../../../../src/agentcore_rl_toolkit/backends/tinker_api/README.md#connect-an-endpoint).

## Train

Deploy one of the [math test agents](../../../../tests/runtime/agents/math/README.md), then
prepare the data and config:

```bash
cd examples/strands_math_agent/train/tinker_api
python prepare_data.py gsm8k-train.jsonl
python prepare_data.py gsm8k-test.jsonl --split test
cp config.json.example config.json
```

Fill in the endpoint, runtime ARN, gateway address, dataset paths, and output directory in
`config.json`, then run:

```bash
python -m agentcore_rl_toolkit.backends.tinker_api.train config.json
```

[Run training](../../../../src/agentcore_rl_toolkit/backends/tinker_api/README.md#run-training)
describes the dataset contract, rewards, concurrency options, and outputs.
