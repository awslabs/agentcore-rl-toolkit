# Training the math agent with verl

Train the [GSM8K math agent](../../README.md) with synchronous GRPO on one 8-GPU node, using
Qwen3-4B-Instruct-2507:

| Script | Training |
|---|---|
| `fsdp_fft_sync_grpo.sh` | FSDP full fine-tuning |
| `fsdp_lora_sync_grpo.sh` | FSDP LoRA |
| `megatron_lora_sync_grpo.sh` | Megatron LoRA |

The scripts share `agentcore_agent.yaml`, which holds the agent loop's settings. Each
script's header records its validated settings.

## Install

Install the [verl backend](../../../../src/agentcore_rl_toolkit/backends/verl/README.md#install).
The Megatron script also needs the
[Megatron engine](../../../../src/agentcore_rl_toolkit/backends/verl/README.md#megatron-engine).

## Train

Deploy `rl_app.py` as in [Deploy with the AgentCore CLI](../../README.md#deploy-with-the-agentcore-cli).
Its Runtime sessions must reach the gateway ports on the trainer nodes; see
[rollouts and trajectory capture](../../../../src/agentcore_rl_toolkit/backends/verl/README.md#rollouts-and-trajectory-capture).

```bash
cd examples/strands_math_agent/train/verl
export AGENT_RUNTIME_ARN=arn:aws:bedrock-agentcore:...:runtime/...
python preprocess_gsm8k.py --output-dir gsm8k
./fsdp_fft_sync_grpo.sh
```

Arguments to a script are Hydra overrides, for example
`./fsdp_fft_sync_grpo.sh trainer.logger='["console","wandb"]'`.
