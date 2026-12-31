# Training the math agent with SageMaker

`prepare_gsm8k.py` writes the GSM8K payloads for the [math agent](../../README.md) as
`gsm8k_agent_{train,test}.parquet`, for GRPO on SageMaker Training Sessions.

Follow the [SageMaker backend setup guide](../../../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md):
[step 2](../../../../src/agentcore_rl_toolkit/backends/sagemaker/SETUP.md#2-prepare-training-dataset)
runs this script, and step 3 points `dataset_path` and `eval_dataset_path` at its output.
