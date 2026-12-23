# Trn/GPU Hybrid Training

This example trains the [AppWorld agent](../strands_appworld_agent/README.md) with SkyRL on GPU
while rollouts sample on Trn2. The agent is the original example's
[`rl_app.py`](../strands_appworld_agent/rl_app.py), unchanged; this folder adds only the training
configuration. The settings are those of the [reference run](#reference-run) below. Trn2 and the
model are this example's choices; the [hybrid training section](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/README.md#hybrid-training-gpu-trainer-with-separate-sampling-hardware)
covers other sampling hardware.

| Part | Setting |
|---|---|
| Model | Qwen3.8-27B, bf16, thinking disabled |
| Agent | The AppWorld example on AgentCore Runtime, one session per rollout |
| Trainer | One `p5.48xlarge` (8 × H100): SkyRL `a6c07705` with ART's patches, Megatron TP4, LoRA rank 8 on all linear layers |
| Sampler | One `trn2.48xlarge`: vLLM-Neuron, 8 replicas of TP8 with 16 sequences each, 64K context, bf16 KV cache |
| Training data | AppWorld's `train` split (90 tasks), 4 epochs |
| Schedule | 20 steps of 18 tasks × 16 rollouts, one optimizer step per batch: 5,760 rollouts |
| Evaluation | `dev` split (57 tasks) every 5 steps; held-out `test_normal` and `test_challenge` (585 tasks) after training |

## Deploy the agent

Deploy the original example's runtime as described in its
[Deploy](../strands_appworld_agent/README.md#deploy) section, in VPC mode, with a security group
that can reach the ART gateway's port. If you set the Runtime's `maxLifetime`, keep it above
`rollout_timeout` (1,800 s here); the reference run used 3,600 s. Set the deployed Runtime ARN in
the training config.

## Prepare tasks

Each dataset row is one agent payload, `{"task_id": ...}`. The training loop takes `batch_size`
rows per step in file order, so 20 steps of 18 tasks use 360 rows: the 90 `train` tasks four
times, each epoch shuffled. Run this where you ran `appworld download data`:

```python
import json
import random
from pathlib import Path

splits = Path("data/datasets")
train = splits.joinpath("train.txt").read_text().split()
with open("appworld_train_4ep.jsonl", "w") as f:
    for epoch in range(4):
        ids = list(train)
        random.Random(epoch).shuffle(ids)
        f.writelines(json.dumps({"task_id": t}) + "\n" for t in ids)
with open("appworld_dev.jsonl", "w") as f:
    dev = splits.joinpath("dev.txt").read_text().split()
    f.writelines(json.dumps({"task_id": t}) + "\n" for t in dev)
```

## Train with SkyRL and Trn2

Run the training loop in an environment with ART's Tinker API dependencies
(see the [Tinker API recipe](../../src/agentcore_rl_toolkit/backends/tinker_api/README.md)),
separately from the Runtime's agent dependencies.

### Trainer

Start the SkyRL trainer as described in the
[external sampling guide](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/README.md#launch-the-trainer).
The reference run's `SKYRL_BACKEND_CONFIG`, without its log and LoRA sync paths:

```json
{
  "trainer.placement.policy_num_nodes": 1,
  "trainer.placement.policy_num_gpus_per_node": 8,
  "trainer.policy.language_model_only": true,
  "trainer.policy.megatron_config.tensor_model_parallel_size": 4,
  "trainer.policy.megatron_config.pipeline_model_parallel_size": 1,
  "trainer.policy.megatron_config.context_parallel_size": 1,
  "trainer.policy.megatron_config.lora_config.lora_type": "lora",
  "trainer.policy.megatron_config.lora_config.merge_lora": false,
  "trainer.policy.model.lora.target_modules": "all-linear",
  "trainer.micro_forward_batch_size_per_gpu": 1,
  "trainer.micro_train_batch_size_per_gpu": 1,
  "trainer.max_prompt_length": 32768,
  "generator.sampling_params.max_generate_length": 4096
}
```

The prompt and generation limits match the loop's `max_context_tokens` and `max_new_tokens`.

### Sampler

Start the vLLM-Neuron server on Trn2 as described in its
[launch instructions](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/vllm_neuron/README.md#launch-the-server).
The shipped profile serves Qwen3.6-27B. Qwen3.8-27B has the same architecture, and the reference
run served it with these settings:

| Setting | Value |
|---|---|
| Parallelism | `tensor-parallel-size` 8, `data-parallel-size` 8 (all 64 logical cores) |
| Sequences | `max-num-seqs` 16 per replica, 128 in total |
| Context | `max-model-len` 65536, `max-num-batched-tokens` 2048 |
| Cache | Prefix caching, bf16 KV cache |
| Scheduling and sampling | Async scheduling, in-graph NKI sampling, `logprobs-mode` `processed_logprobs`, `generation-config` `vllm` |
| `neuron_config` buckets | `num_seqs_buckets` [1, 2, 4, 8, 16]; `decode_context_length_buckets` [4096, 8192, 12288, 16384, 24576, 32768]; `num_batched_tokens_buckets` [256, 512, 1024, 2048] |
| Refresh | `ART_WEIGHT_REFRESH_MODE=delta`, `ART_SAMPLED_LOGPROBS_ONLY=1` |

Put them in a profile beside the shipped one, `config/trn2.48xlarge/qwen3.8-27b.yaml` with its
`.env`, and select it with `ART_SERVING_PROFILE=qwen3.8-27b`. The reference run's sampler also
used components that ART does not ship yet; see
[Beyond this repository](#beyond-this-repository).

### Training loop

Copy `config.tinker.json.example` and set the runtime ARN, model paths, datasets and addresses.
`endpoint` points to the SkyRL API, which forwards sampling to Trn2. `base_model` is resolved by
the training host and `tokenizer` by the ART client. Bind the gateway to a private address
reachable from the Runtime's VPC, and allow its security group to reach that port. Then run,
from this directory:

```bash
python -m agentcore_rl_toolkit.backends.tinker_api.train config.tinker.json
```

- `rollout_concurrency` 288 runs a whole step's rollouts at once, and `tps_limit` 4 starts their
  sessions at four per second.
- `rollout_timeout` bounds each agent execution, including the first model call's wait for a new
  checkpoint to load on Trn2.
- Training rollouts sample at the loop's temperature 1.0 and `top_p` 1.0. In-loop evaluation runs
  greedy (`evaluation_temperature` 0.0) on the `dev` split every 5 steps, and checkpoints are kept
  every 5 steps.

A group with no reward variation produces no optimizer update; inspect `train/optimizer_steps` in
`metrics.jsonl` and the recorded rollouts when assessing whether training occurred.

## Evaluate on held-out tasks

Evaluate the final checkpoint on `test_normal` (168 tasks) and `test_challenge` (417 tasks) with
the original example's [evaluator](../strands_appworld_agent/README.md#evaluate), greedy, with
`sampling_params = {temperature = 0.0, max_completion_tokens = 4096}`:

```bash
python evaluate.py --dataset test_normal --exp_id step20_test_normal --max_concurrent 50 --timeout 1800
python evaluate.py --dataset test_challenge --exp_id step20_test_challenge --max_concurrent 50 --timeout 1800
```

The reference run merged the step-20 adapter into the base and served it with stock vLLM 0.32.0
on a `p5.48xlarge` (TP2 × DP4, 64K context). SkyRL's Megatron export names tensors after the full
checkpoint (`base_model.model.model.language_model.layers.N...`). A PEFT merge into the text-only
model expects `base_model.model.model.layers.N...`; without renaming, it matches no tensors and
leaves the base unchanged. Task success below is the share of tasks with reward 1.0, that is, with
every unit test passing.

## Reference run

The run above, compared with a GPU-only run that is identical except for the sampler: a second
`p5.48xlarge` running stock vLLM 0.32.0 (TP2 × DP4, 32 sequences per replica, bf16 KV cache) with
ART's sampler middleware.

| Learning | Trn2 sampler | GPU sampler |
|---|---|---|
| Dev task success at steps 0, 5, 10, 15, 20 (57 tasks) | 77.2, 77.2, 82.5, 84.2, 84.2% | 71.9, 75.4, 80.7, 80.7, 86.0% |
| Mean training reward, epochs 1 to 4 | 0.929, 0.941, 0.952, 0.964 | 0.935, 0.940, 0.951, 0.967 |
| Rollout vs training logprob difference, generated tokens, mean absolute | 0.0053 | 0.0053 |
| Failed training rollouts (of 5,760) | 11 | 12 |

Step 0 is the same base model on each run's own sampler; greedy decoding diverges on small
numerical differences, so the two curves start three tasks apart.

| Held-out task success, step 20 (one H100 eval engine, mean ± SD of 5 runs) | Base model | Trn2 sampler | GPU sampler |
|---|---|---|---|
| `test_normal` (168 tasks) | 72.0% | 85.5% ± 0.8 | 86.8% ± 1.3 |
| `test_challenge` (417 tasks) | 48.2% | 58.4% ± 0.4 | 58.4% ± 0.7 |
| Both (585 tasks) | 55.0% | 66.2% ± 0.2 | 66.5% ± 0.7 |

The GPU sampler's 0.3-point lead on both splits is not significant: paired over tasks, its 95%
confidence interval is −0.7 to +1.4 points (p = 0.57).

| Time | Trn2 sampler | GPU sampler |
|---|---|---|
| Wall time, 20 steps | 4.40 h | 4.44 h |
| Median step | 758 s | 776 s |
| Rollouts, total | 1.90 h | 1.32 h |
| Weight load per update, median (prepare while serving + refresh while paused) | 180 s (90 + 93) | 302 s (120 + 183) |
| Rollout tokens generated | 9.45 M | 9.60 M |
| Sampler start-up | 54 min (cold compile cache) | Under 2 min |

### Beyond this repository

The reference run's agent, training loop, trainer and SkyRL patches are this repository's. It
also used:

- **Sampler build.** A vLLM-Neuron build for Qwen3.8-27B with RL serving optimizations that are
  not released yet (finer buckets, rollout prefix affinity and NKI kernel settings);
  [vllm-neuron PR #131](https://github.com/vllm-project/vllm-neuron/pull/131) is the public port.
- **Refresh worker.** A subclass of ART's `WeightRefreshWorker` that runs the
  weight-preparation process with 96 CPU threads instead of the one it inherits from
  vLLM-Neuron's workers (preparation 90 s instead of about 310 s), and runs `gc.collect()` and
  `malloc_trim` after each stage and apply. Without the latter, all-linear updates exhausted the
  host's 2 TB of memory at the ninth refresh.
- **Training loop wrapper.** One warm-up sample after each checkpoint save, so that a step's 288
  first requests do not all start the same checkpoint download. The wrapper also sends each update
  as `forward_backward` requests of 8 datums; the update is the same.
