# Training the math agent with slime

Install the [slime backend](../../../../src/agentcore_rl_toolkit/backends/slime/README.md)
first.

## Configure

```bash
cd examples/strands_math_agent/train/slime
cp config.yaml.example config.yaml
# edit config.yaml: set rollout_session_backend.agentcore_runtime_arn, etc.
```

## Train

```bash
bash train.sh
```

`train.sh` reads the slime checkout, model, and data paths from environment variables; see
[Launch training](../../../../docs/site/src/content/docs/guides/slime-backend-setup.md#launch-training)
in the setup guide.
