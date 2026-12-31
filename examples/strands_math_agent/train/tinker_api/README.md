# Training the math agent with the Tinker API

Train the [GSM8K math agent](../../README.md) with GRPO through a Tinker-compatible endpoint,
using Qwen3.5-4B with thinking disabled. `prepare_data.py` writes the GSM8K payloads as JSONL,
and `config.json.example` is the run configuration.

Follow [Run the math example](../../../../src/agentcore_rl_toolkit/backends/tinker_api/README.md#run-the-math-example)
in the Tinker API backend guide, which also covers installation and connecting an endpoint.
