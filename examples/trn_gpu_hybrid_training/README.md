# Trn/GPU Hybrid Training

This example trains the [AppWorld agent](../strands_appworld_agent/README.md) with SkyRL on GPU
while rollouts sample on Trn2. The agent is the original example's
[`rl_app.py`](../strands_appworld_agent/rl_app.py), unchanged; this folder adds the task files and
the trainer, sampler and training-loop configuration. The settings are those of the
[reference run](#reference-run) below. Trn2 and the model are this example's choices; the
[hybrid training section](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/README.md#hybrid-training-gpu-trainer-with-separate-sampling-hardware)
covers other sampling hardware.

| Part | Setting |
|---|---|
| Model | Qwen3.8-27B (`Qwen/Qwen3.8-27B` on Hugging Face), bf16, thinking disabled |
| Agent | The AppWorld example on AgentCore Runtime, one session per rollout |
| Trainer | One `p5.48xlarge` (8 × H100): SkyRL `a6c07705` with ART's patches, Megatron TP4 × DP2, LoRA rank 8 on all linear layers |
| Sampler | One `trn2.48xlarge`: vLLM-Neuron, 8 replicas of TP8 with 16 sequences each, 64K context, bf16 KV cache |
| Training data | AppWorld's `train` split (90 tasks), 4 epochs |
| Schedule | 20 steps of 18 tasks × 16 rollouts, one optimizer step per batch: 5,760 rollouts |
| Evaluation | `dev` split (57 tasks) every 5 steps; held-out `test_normal` and `test_challenge` (585 tasks) after training |

| File | Used in |
|---|---|
| [`prepare_tasks.py`](prepare_tasks.py) | [Prepare tasks](#prepare-tasks): writes the training and `dev` task files |
| [`skyrl_backend_config.json`](skyrl_backend_config.json) | [Trainer](#trainer): SkyRL's `SKYRL_BACKEND_CONFIG` |
| [`vllm_neuron/qwen3.8-27b.yaml`](vllm_neuron/qwen3.8-27b.yaml), [`vllm_neuron/qwen3.8-27b.env`](vllm_neuron/qwen3.8-27b.env) | [Sampler](#sampler): the vLLM-Neuron serving profile |
| [`agent_constraints.txt`](agent_constraints.txt) | [Deploy the agent](#deploy-the-agent): the reference image's package versions |
| [`config.tinker.json.example`](config.tinker.json.example) | [Training loop](#training-loop): ART's loop configuration |

Commands run from this folder unless a step names another.

## Deploy the agent

Deploy the original example's runtime as described in its
[Deploy](../strands_appworld_agent/README.md#deploy) section, in VPC mode, with a security group
that can reach the ART gateway's port. If you set the Runtime's `maxLifetime`, keep it above
`rollout_timeout` (1,800 s here); the reference run used 3,600 s. Set the deployed Runtime ARN in
the training config.

The reference image differed from the example's Dockerfile in two lines. Its `uv pip install`
added `-c constraints.txt`, with this folder's [`agent_constraints.txt`](agent_constraints.txt)
copied into the AppWorld example's folder as `constraints.txt` (for example `strands-agents`
1.67.0, `openai` 3.59.0, `bedrock-agentcore` 1.25.4). It started `python -m rl_app` without
`opentelemetry-instrument`. Make both changes to build the same image; without the constraints, the
example's open version ranges resolve to the newest releases.

## Prepare tasks

Download AppWorld's data in the original example's folder, as in its
[Installation](../strands_appworld_agent/README.md#installation) section. Then write the task
files:

```bash
python prepare_tasks.py
```

The script reads AppWorld's split lists from `../strands_appworld_agent/data/datasets`
(`--datasets` selects another copy) and writes, in this folder, the two files that
`config.tinker.json.example` names:

- `appworld_train_4_epochs.jsonl`: the 90 `train` tasks four times, each epoch shuffled with a
  fixed seed (360 rows).
- `appworld_dev.jsonl`: the 57 `dev` tasks, for in-loop evaluation.

Each row is one agent payload, `{"task_id": ...}`. The training loop has no notion of epochs: each
step takes the next `batch_size` rows in file order, so 20 steps of 18 tasks use all 360 rows. The
script fails if the training file has fewer than `steps × batch_size` rows for
`config.tinker.json`, or for the example when that is absent.

## Train with SkyRL and Trn2

Follow the five steps of ART's
[hybrid training section](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/README.md#hybrid-training-gpu-trainer-with-separate-sampling-hardware):
SkyRL version and patches, network and permissions, the trainer, the sampler and the training loop.
Every host needs this repository and the base checkpoint, at `/models/Qwen3.8-27B` in the commands
below. The reference run ran the training loop on the trainer host, where the config's `endpoint`
reaches SkyRL's API on its default loopback address. This example's settings for the last three
steps follow.

### Trainer

Start the trainer as described in its
[launch instructions](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/README.md#launch-the-trainer),
with these settings:

```bash
export SKYRL_DIR=/path/to/SkyRL                      # the patched checkout
export MODEL_DIR=/models/Qwen3.8-27B                 # SkyRL's base model; the loop's base_model
export SKYRL_STATE_DIR=/path/to/skyrl-state          # SkyRL's database and local state
export SKYRL_BACKEND_CONFIG=$PWD/skyrl_backend_config.json
```

Unless all of `SKYRL_DIR`, `MODEL_DIR` and `SKYRL_STATE_DIR` are set, `serve.sh` takes its paths
from `environment.sh`, the single-node EC2 layout. With all three set it skips that file, so set its
runtime settings as the reference trainer had them: `CUDA_DEVICE_MAX_CONNECTIONS=1`, no `NVTE_*`
attention variable (Megatron selects the backend and rejects a conflicting one), and Transformer
Engine's NVIDIA libraries on `LD_LIBRARY_PATH` and `CUDNN_PATH` as the launch instructions
describe. In `skyrl_backend_config.json`, set
`trainer.log_path` and `trainer.policy.model.lora.lora_sync_path` to directories on the trainer
host. Its prompt and generation limits match the loop's `max_context_tokens` and `max_new_tokens`.

### Sampler

Add this folder's serving profile beside the shipped one, and select it and the base:

```bash
cp vllm_neuron/qwen3.8-27b.yaml vllm_neuron/qwen3.8-27b.env \
  ../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/vllm_neuron/config/trn2.48xlarge/
export ART_SERVING_PROFILE=qwen3.8-27b
export ART_BASE_CHECKPOINT=/models/Qwen3.8-27B
```

Then start the vLLM-Neuron server on Trn2 with the other settings of its
[launch instructions](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/vllm_neuron/README.md#launch-the-server),
from the serving folder's
[container image](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/vllm_neuron/README.md#container-image);
copy the profile before building the image, so that the image includes it. The image builds
vLLM-Neuron from
[vllm-project/vllm-neuron#131](https://github.com/vllm-project/vllm-neuron/pull/131) at `b3dc962`
on Neuron SDK 2.34.1.
Qwen3.8-27B has the architecture of the shipped profile's Qwen3.6-27B
(`Qwen3_5ForConditionalGeneration`). This profile sets what the reference run passed to vLLM: 8
replicas of TP8 with 16 sequences each on all 64 logical cores, 64K context, prefix caching,
in-graph NKI sampling and the run's bucket lists. Its header lists the defaults the other settings
took. Weight refresh uses `serve.sh`'s default `delta` mode. The reference run's first start, at
DP8 with a cold compile cache, took 54 minutes, and the container image's took 52 minutes on a new
`trn2.48xlarge`; under a systemd task limit, compile at DP1 first as the launch instructions
describe. Start the training loop once the server answers `/health`.

The reference sampler also used a refresh worker that ART does not ship yet
([#278](https://github.com/awslabs/agentcore-rl-toolkit/pull/278)); without the worker's memory
release, all-linear updates exhausted the sampler host's memory at the ninth refresh. See
[Beyond this repository](#beyond-this-repository).

### Training loop

Install the `tinker_skyrl` extra and then `tinker==0.27.2`, the client version that SkyRL
`a6c07705` accepts (see
[SkyRL version and patches](../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/README.md#skyrl-version-and-patches)),
separately from the Runtime's agent dependencies. Copy `config.tinker.json.example` to
`config.tinker.json` in this folder and set the runtime ARN, model paths and addresses. `endpoint`
points to the SkyRL API, which forwards sampling to Trn2. `base_model` is resolved by the training
host and `tokenizer` by the ART client. Bind the gateway to a private address reachable from the
Runtime's VPC, and allow its security group to reach that port. Each run needs a new
`output_dir`; the loop does not start in one that already holds a `config.json`. Then run:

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

A group with no reward variation contributes no training data, and a step in which every group
lacks variation makes no optimizer update; inspect `train/optimizer_steps` in `metrics.jsonl` and
the recorded rollouts when assessing whether training occurred.

## Evaluate on held-out tasks

The reference run evaluated the final adapter on `test_normal` (168 tasks) and `test_challenge`
(417 tasks), merged into the base and served with stock vLLM 0.32.0 on one `p5.48xlarge`. On that
host, in the vLLM environment with `boto3` and `peft` installed:

1. Merge the adapter with ART's sampler preparation, which downloads it from the trainer's
   checkpoint base:

   ```bash
   export ART_BASE_CHECKPOINT=/models/Qwen3.8-27B
   export ART_MERGED_CHECKPOINTS_DIR=/models/merged                   # an existing directory
   export ART_TRAINER_CHECKPOINTS_URI=s3://BUCKET/skyrl-checkpoints   # the trainer's SKYRL_CHECKPOINTS_BASE
   export AWS_REGION=REGION
   aws s3 ls "$ART_TRAINER_CHECKPOINTS_URI/" --recursive | grep /sampler_weights/ss | sort | tail -1
   VERSION=MODEL_ID_ssN_seqM    # from that archive's MODEL_ID/sampler_weights/ssN_seqM.tar.gz
   PYTHONPATH=../../src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving \
     python -m skyrl_sampler.prepare "$VERSION" "/tmp/$VERSION.json" full
   ```

   SkyRL uploads an archive each time the loop saves sampler weights:
   `<model_id>/sampler_weights/ss<N>_seq<M>.tar.gz`, where `<model_id>` is the ID SkyRL gave the
   training run (not the base model's name), `ss0` holds the weights before training and `ss<N>`
   those after the N-th optimizer step. The listing, sorted by upload time, ends with the final one;
   copy its name as listed (`model_64984bc0_ss20_seq526` in the reference run). The merge writes the
   weights, in the base's layout, to `$ART_MERGED_CHECKPOINTS_DIR/$VERSION`. It prints nothing; on
   failure it exits with status 1, and the status file (`/tmp/$VERSION.json`) holds the error.

2. Copy the base's configuration and tokenizer files there, and serve the merged checkpoint:

   ```bash
   find "$ART_BASE_CHECKPOINT" -maxdepth 1 -type f ! -name '*.safetensors' \
     ! -name 'model.safetensors.index.json' -exec cp -t "$ART_MERGED_CHECKPOINTS_DIR/$VERSION" {} +
   vllm serve "$ART_MERGED_CHECKPOINTS_DIR/$VERSION" --served-model-name qwen3.8-27b-appworld \
     --trust-remote-code --language-model-only --tensor-parallel-size 2 --data-parallel-size 4 \
     --max-model-len 65536 --max-num-seqs 16 --enable-prefix-caching --async-scheduling \
     --logprobs-mode processed_logprobs --generation-config vllm --enable-auto-tool-choice \
     --tool-call-parser qwen3_coder --reasoning-parser qwen3
   ```

   The Runtime calls this server on port 8000, so allow the Runtime's security group to reach it.

3. In the original example's folder, set `config.toml` as in its
   [Evaluate](../strands_appworld_agent/README.md#evaluate) section, with this server and greedy
   sampling without thinking:

   ```toml
   [eval]
   base_url = "http://EVAL_SERVER_PRIVATE_IP:8000/v1"
   model_id = "qwen3.8-27b-appworld"
   sampling_params = {temperature = 0.0, max_completion_tokens = 4096, extra_body = {chat_template_kwargs = {enable_thinking = false}}}
   ```

   Then run:

   ```bash
   python evaluate.py --dataset test_normal --exp_id final_test_normal --max_concurrent 64 --timeout 1800
   python evaluate.py --dataset test_challenge --exp_id final_test_challenge --max_concurrent 64 --timeout 1800
   ```

The reference evaluation sent this agent the same payload and sampling settings from a workspace
driver, 64 tasks at once, with the agent image in local containers instead of on AgentCore Runtime;
each run used the same 1,800 s task timeout. Task success below is the share of tasks with reward
1.0, that is, with every unit test passing. Step 1's merge maps the adapter's tensor names to the base checkpoint's, so the adapter needs no
renaming. Another merge tool may not: SkyRL's Megatron export names tensors after the full
vision-language checkpoint (`base_model.model.model.language_model.layers.N...`), and a PEFT merge
into the language model alone, which expects `base_model.model.model.layers.N...`, matches no
tensors and leaves the base unchanged.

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

The GPU sampler's 0.3-point lead over both splits combined is not significant: paired over tasks,
its 95% confidence interval is −0.7 to +1.4 points (p = 0.57).

| Time | Trn2 sampler | GPU sampler |
|---|---|---|
| Wall time, 20 steps | 4.40 h | 4.44 h |
| Median step | 758 s | 776 s |
| Rollouts, total | 1.90 h | 1.32 h |
| Weight load per update, median (prepare while serving + refresh while paused) | 180 s (90 + 93) | 302 s (120 + 183) |
| Rollout tokens generated | 9.45 M | 9.60 M |
| Sampler start-up | 54 min (cold compile cache) | Under 2 min |

### Beyond this repository

The reference run's agent, task files, training loop, trainer settings, SkyRL patches and serving
profile are this repository's. It also used:

- **Sampler build.** vLLM-Neuron `60c81c9` (vLLM 0.32) with an NKI kernel library patched for
  512-row MLP gate/up tiles (bit-exact; the profile's `MLPB_*` settings). That vLLM-Neuron tree is
  in [vllm-neuron PR #131](https://github.com/vllm-project/vllm-neuron/pull/131), whose head
  `b3dc962`, the container image's build, adds a fix that keeps this profile's batch limits under
  `--config` and a tutorial. The image has the released kernel library.
- **Refresh worker.** A subclass of ART's `WeightRefreshWorker` that runs the
  weight-preparation process with 96 CPU threads instead of the one it inherits from
  vLLM-Neuron's workers (preparation 90 s instead of about 310 s), and runs `gc.collect()` and
  `malloc_trim` after each stage and apply. Without the latter, all-linear updates exhausted the
  host's 2 TB of memory at the ninth refresh.
  [#278](https://github.com/awslabs/agentcore-rl-toolkit/pull/278) adds both to ART's worker.
- **GPU-only run's sampler.** ART's sampler middleware on stock vLLM, with a weight-refresh loader
  for vLLM's CUDA workers; ART ships only the vLLM-Neuron loader.
- **Training loop wrapper.** One warm-up sample after each checkpoint save, so that a step's 288
  first requests do not all start the same checkpoint download. The wrapper also sends each update
  as `forward_backward` requests of 8 datums; the update is the same.
