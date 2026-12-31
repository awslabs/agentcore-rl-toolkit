# Training the math agent with SageMaker

Train the [GSM8K math agent](../../README.md) with GRPO on SageMaker Training Sessions,
following the [SageMaker backend setup guide](../../../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md).

1. Deploy `rl_app.py` as in [Deploy with the AgentCore CLI](../../README.md#deploy-with-the-agentcore-cli),
   in the VPC the [setup guide](../../../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md)
   describes.
2. [Install](../../../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md#1-install-agentcore-rl-toolkit-and-sagemaker-training-sdk)
   the toolkit and the SageMaker training SDK.
3. Write the GSM8K payloads as `gsm8k_agent_{train,test}.parquet`:

   ```bash
   python examples/strands_math_agent/train/sagemaker/prepare_gsm8k.py \
       --output-dir /path/to/data/gsm8k
   ```

4. [Set up the config](../../../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md#3-set-up-config)
   with `dataset_path` and `eval_dataset_path` pointing at those files, and
   [run the training](../../../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md#4-run-the-training).
