# slime backend

Train an `AgentCoreRuntimeApp` agent with [slime](https://github.com/THUDM/slime) through
its generate and reward post-process hooks. The
[slime backend setup guide](../../../../docs/site/src/content/docs/guides/slime-backend-setup.md)
covers configuration, data, and launch.

## Install

1. Create a Python 3.12 venv:

   ```bash
   cd /path/to/agentcore-rl-toolkit
   uv venv --python 3.12
   ```

2. Activate it:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies from the repo root (the install script clones `Megatron-LM` and
   `slime` there):

   ```bash
   bash src/agentcore_rl_toolkit/backends/slime/scripts/install_slime.sh
   ```

## Recipes

- [GSM8K math agent](../../../../examples/strands_math_agent/train/slime/)
