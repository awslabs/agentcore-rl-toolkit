# vLLM-Neuron sampling server

This server implements the [external sampling contract](../README.md#sampling-server-contract)
on vLLM-Neuron (AWS Trainium) while SkyRL trains LoRA on GPU. The
[external sampling guide](../README.md) covers the design, versions, trainer launch,
network and permissions; this page covers the Neuron profiles, launch and refresh
implementation. The Neuron host needs no SkyRL install.

## Serving profiles

The shipped profile, Qwen3.6-27B on `trn2.48xlarge`, is an example: add a profile for
each model and instance type you serve.

Serving profiles live under `config/<instance-type>/<model>.yaml`, with that profile's
Neuron runtime environment in `<model>.env` beside it, because
parallelism, device selection and compiler settings depend on the exact instance.
[`trn2.48xlarge/qwen3.6-27b.yaml`](config/trn2.48xlarge/qwen3.6-27b.yaml) serves
Qwen3.6-27B. Profiles contain inference parallelism, context limits, cache, sampling
and compiler settings for the model, serving workload and instance type. They are
passed to vLLM's `--config`, which accepts only vLLM settings, so the instance type is
recorded in the path and each file's header rather than as a key.

| Instance type | Model | Parallelism | Max sequences per replica | Context | Prefix caching |
|---|---|---|---|---|---|
| `trn2.48xlarge` | Qwen3.6-27B | TP8 / DP8, async scheduling, in-graph NKI sampling | 8 (64 total) | 65,536 | Enabled |

The profile uses all 64 logical cores (`NEURON_VISIBLE_DEVICES=0-63`) with
`NEURON_PLATFORM_TARGET_OVERRIDE=trn2` and LNC2, vLLM-Neuron's default for this model. Each
replica is TP8, so a smaller allocation can lower `data-parallel-size` and
`data-parallel-size-local` with `NEURON_VISIBLE_DEVICES` covering TP × DP cores
(`serve.sh` refuses to start when the counts differ); the compiled graphs are per replica and
are reused. It requires a vLLM-Neuron build with
Qwen3.6 support (validated: the [container image](#container-image)'s vLLM-Neuron, vLLM 0.32.0,
Neuron SDK 2.34.1). In-graph sampling rejects top-k and top-p filtering, including the
model's `generation_config.json` defaults, so requests must send `top_k: -1` and
`top_p: 1.0`; SkyRL's external client does. It also returns only each sampled token's logprob,
so the profile's `.env` sets `ART_SAMPLED_LOGPROBS_ONLY=1`: completion requests for one logprob
per token (SkyRL sends `logprobs: true`) are sent as `logprobs: 0`, and requests for more are
rejected with HTTP 400.

The first start compiles and warms up the graphs: 28 minutes at DP8 with the
[container image](#container-image) on a new `trn2.48xlarge`. Where the host's task limit is
lower than the DLAMI's (eight replicas compiling at once exceeded a 32,768-task systemd limit with
an earlier build), compile with one replica (`NEURON_VISIBLE_DEVICES=0-7`, extra arguments
`--data-parallel-size 1 --data-parallel-size-local 1`) and then start DP8 from the cache. Keep the
compile cache.

Select the profile matching the actual checkpoint. Changing `--model` or
`ART_BASE_CHECKPOINT` does not select a different YAML automatically. The startup
command below selects it with `instance_type` and `profile`; other models and instance
types need their own validated serving profile. Deploy this folder (`serve.sh` and `config/`) together with the sibling
[`skyrl_sampler/`](../skyrl_sampler/) package; `serve.sh` puts their parent folder on `PYTHONPATH`.

The server is stock `vllm serve` with this folder's plugins. Pass
`--config /path/to/serving/vllm_neuron/config/trn2.48xlarge/qwen3.6-27b.yaml`, the local
model checkpoint and `--served-model-name`; explicit CLI arguments override YAML settings.

## Launch the server

Start the trainer as described in [Launch the trainer](../README.md#launch-the-trainer).
Then, on the Neuron host (a `trn2.48xlarge` for the example profile), inside the Neuron
environment with that vLLM-Neuron build, run [`serve.sh`](serve.sh):

```bash
export ART_BASE_CHECKPOINT=/models/Qwen3.6-27B                  # this host: immutable base, local NVMe
export ART_MERGED_CHECKPOINTS_DIR=/models/merged-cache           # this host: existing dir, same file system
export ART_TRAINER_CHECKPOINTS_URI=s3://BUCKET/skyrl-checkpoints # S3: the trainer's SKYRL_CHECKPOINTS_BASE
export AWS_REGION=REGION                                        # the bucket's region, unless the host has one
export VLLM_NEURON_BIND_HOST=PRIVATE_IP VLLM_API_KEY=SHARED_KEY   # or omit both for loopback
bash "$ART_REPO/src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/vllm_neuron/serve.sh"
```

The script starts stock `vllm serve` with the serving folder on `PYTHONPATH`,
`--middleware skyrl_sampler.ModelResolver` and `--worker-extension-cls skyrl_sampler.WeightRefreshWorker`,
the profile selected by `ART_INSTANCE_TYPE` (default `trn2.48xlarge`) and
`ART_SERVING_PROFILE` (default `qwen3.6-27b`), and that profile's `.env` settings; values
already in the environment take precedence. It serves on port 8000 as model `initial`
(`VLLM_NEURON_PORT`, `ART_MODEL_VERSION`) and passes extra arguments to `vllm serve`. It
binds to `VLLM_NEURON_BIND_HOST`, default `127.0.0.1`; any other address requires
`VLLM_API_KEY`, which vLLM and ART's middleware both enforce, and which the trainer sends
as `SKYRL_EXTERNAL_INFERENCE_API_KEY` (see
[Network and permissions](../README.md#network-and-permissions)). Missing or invalid
settings stop the launch. On an instance launched without EFA interfaces, also set
`NEURON_SKIP_EFA_AFFINITY=1`: vLLM-Neuron otherwise looks up each worker's EFA device for its
CPU affinity and stops at startup with `No EFA device found`.

The compile cache defaults to `~/.cache/art-inference/<instance-type>/<profile>`; set
`NEURON_LIBTORCH_CACHE_ROOT` to reuse an existing one, and keep it stable across restarts.
With a warm compile cache, startup still warms up every graph: 25 minutes with the container
image. By default each refresh writes only the tensors the adapter changes (about 3.4 GB for
rank-8 q/k/v/o LoRA on Qwen3.6-27B) under
`ART_MERGED_CHECKPOINTS_DIR`; `ART_WEIGHT_REFRESH_MODE=full` writes a complete merged checkpoint
(about 51 GB) instead. A full merge rewrites only the shards that hold adapter targets and hard-links
the others from the base, which works only when `ART_BASE_CHECKPOINT` and `ART_MERGED_CHECKPOINTS_DIR`
are on the same file system; otherwise every unchanged shard is copied on each full refresh. Keep both
on one local instance-store NVMe volume (`trn2.48xlarge` has four; one is enough). Instance storage is
erased when the instance stops, so keep the compile cache on persistent storage such as the root
EBS volume; the base can be downloaded again and merged checkpoints are rebuilt from S3.

### Multiple nodes

To add replicas beyond one instance, run `serve.sh` on every node with the same profile
and the same `ART_NUM_NODES`, `ART_HEAD_ADDRESS` (the head node's private IP) and
optional `ART_DATA_PARALLEL_RPC_PORT` (default 13345), and with that node's
`ART_NODE_RANK` (0 for the head). The head serves the API for all replicas, using
vLLM's internal data-parallel load balancing, so the trainer keeps one
`SKYRL_EXTERNAL_INFERENCE_URL`. The other nodes run headless replicas and bind no
HTTP port. Each node runs the profile's `data-parallel-size-local` replicas; set
`ART_DATA_PARALLEL_SIZE_LOCAL` to change it together with `NEURON_VISIBLE_DEVICES`.

```bash
# On every node; ART_NODE_RANK=0 on the head, 1..N-1 elsewhere.
export ART_NUM_NODES=2 ART_NODE_RANK=0 ART_HEAD_ADDRESS=HEAD_PRIVATE_IP
bash "$ART_REPO/src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving/vllm_neuron/serve.sh"
```

Every node needs its own base checkpoint, merged-checkpoints directory, compile cache (copy it to
avoid recompiling) and read access to the checkpoints base; `VLLM_API_KEY` and
`VLLM_NEURON_BIND_HOST` apply only to the head. Merged checkpoints stay on the node
that wrote them; only the LoRA archive is read from S3, once per node per update.
vLLM's engine coordination between nodes is unauthenticated, so restrict it to the
sampler nodes (see [Network and permissions](../README.md#network-and-permissions)).
Each replica stays within one node; this does not shard a model across nodes.

### Rollout affinity

Prefix caching is per replica, so the middleware keeps each rollout's turns on one
replica, on one node or several. ART's `TinkerSdkBackend` samples each gateway session
through its own Tinker shadow sampling client, whose requests share a block of
`seq_id` values; SkyRL forwards `X-Session-ID: <sampling_session_id>:<seq_id>`. The
middleware hashes the session and block to a replica and sets vLLM's
`X-data-parallel-rank`. Requests from ordinary sampling clients (block 0, such as
evaluation probes), requests that already name a replica, and single-replica servers
keep vLLM's load-based routing. Pinning does not consider load: replicas whose
rollouts run longer receive more of their turns.

### Container image

Every node must serve identical weights for each version, so it needs the same Neuron
runtime, compiler, Python packages, vLLM-Neuron build, ART source and base checkpoint
revision. [`Dockerfile`](Dockerfile) builds that environment on AWS's vLLM-Neuron container for
Neuron SDK 2.34.1 (`public.ecr.aws/neuron/pytorch-inference-vllm-neuronx`, tag
`0.32.0.1.4.0-neuronx-py314-sdk2.34.1-ubuntu26.04`, pinned by digest: the Neuron runtime, compiler
and vLLM 0.32.0 on Python 3.14). It replaces the container's vLLM-Neuron with
[vllm-project/vllm-neuron#131](https://github.com/vllm-project/vllm-neuron/pull/131) at its head
commit `b3dc962` (the code the hybrid training example's sampler ran, plus a fix that keeps the
serving profile's batch limits), and adds ART's merge dependencies (peft 0.18.1, accelerate 1.15.0)
and the serving folder, with `serve.sh` as the entrypoint. BuildKit fetches that commit from
GitHub; `--build-arg VLLM_NEURON_REPO=... --build-arg VLLM_NEURON_COMMIT=<sha>` selects another,
and `--build-context vllm-neuron-src=/path/to/vllm-neuron` uses a local checkout.
Build with the serving folder as the context, and push the image to a registry the nodes can
read. Then run every node from the same image digest:

```bash
cd "$ART_REPO/src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serving"
docker build -f vllm_neuron/Dockerfile -t REGISTRY/art-vllm-neuron:TAG .

docker run --rm --network host --ipc host $(ls /dev/neuron* | sed 's/^/--device=/') \
  -v /models:/models -v /var/cache/art-neuron:/cache \
  -e ART_BASE_CHECKPOINT -e ART_SERVING_PROFILE -e ART_MERGED_CHECKPOINTS_DIR \
  -e ART_TRAINER_CHECKPOINTS_URI -e AWS_REGION -e VLLM_NEURON_BIND_HOST -e VLLM_API_KEY \
  REGISTRY/art-vllm-neuron@sha256:DIGEST
```

Each `-e NAME` passes the host's value of a setting exported as in
[Launch the server](#launch-the-server); a setting that is not set stays unset, so `serve.sh`
uses its default. Pass the [Multiple nodes](#multiple-nodes) settings the same way. The image
does not include the model, merged checkpoints or compile cache, which are mounted. Mount the
base checkpoint and the merged-checkpoints directory at the paths their settings name (here
`/models` on the host and in the container), from one file system, and mount the compile cache
(`/cache`) from persistent storage. The container runs as UID 1000, which must be able to write
the merged-checkpoints directory and the cache. Host networking keeps the loopback bind and the
nodes' engine coordination ports unchanged, and lets the container read the instance role's
credentials through IMDSv2 (whose default hop limit of 1 rejects requests from a bridged
container). The host still provides the Neuron driver, which runs in the kernel: the image was
validated on a `trn2.48xlarge` from the DLAMI "Deep Learning AMI Neuron PyTorch Inference vLLM
0.32.0.1.4.0 (Ubuntu 24.04)" (Neuron SDK 2.34.1), whose driver is `aws-neuronx-dkms` 2.32.27.0.

## Resident checkpoint refresh

The opt-in text-serving extension retains Neuron workers and compiled graphs while
copying new merged checkpoint weights into the existing device tensors. It is enabled
by the two plugins and the settings above. The initial start still performs normal
compilation/cache loading and warmup.

The plugins are the hardware-independent [`skyrl_sampler`](../skyrl_sampler/) package,
described in [SkyRL sampler plugins](../README.md#skyrl-sampler-plugins-skyrl_sampler). On
vLLM-Neuron, [`skyrl_sampler/neuron.py`](../skyrl_sampler/neuron.py) loads the weights: models are
built from their config, and their `load_weights` shards a checkpoint through
`SafetensorsCheckpoint`, whose mappings (for Qwen3.6, the packed `[q|gate, k, v]` and output
projections) a delta reuses. Merging needs torch, safetensors and peft (for the adapter's
`LoraConfig`; tested with 0.18.1), which the Neuron host's environment must include.

Workers collect garbage and return freed heap memory to the kernel (`malloc_trim`) before and after
staging and after applying. With all-linear LoRA on a 27B model (46 GB deltas, TP8 × DP8 on
`trn2.48xlarge`), host memory stayed at 944–950 GB between 22 refreshes (peak 1,335 GB). Without
the collection, workers kept staged shards until Python's next full garbage collection, and the
ninth refresh ran the 2 TB host out of memory.

The node's preparation child merges with `ART_PREPARE_THREADS` OpenMP threads (default: half the
CPUs); otherwise it would inherit the single thread vLLM-Neuron gives each worker. On the same
setup, 96 threads instead of one cut a refresh from 376 s to 156 s.

Refresh on Neuron is limited to text serving without a vision encoder or speculative decoder.
Delta mode needs a model that loads weights through `SafetensorsCheckpoint`; full mode needs only
`load_weights`. Tests live in repository-root `tests/serving/test_skyrl_sampler.py` and
`tests/vllm_neuron/`.

Validated on `trn2.48xlarge` with Qwen3.6-27B in OfficeBench training with SkyRL FSDP
LoRA on GPU. With the sync profile (`27ba2dd`; TP8 × DP8, then DP4), two updates per run:
refreshes took about 100 s and rollout and training logprobs differed by about 0.004.
With this profile (`76ca872`, async, in-graph sampling; TP8 × DP8), four steps and three
updates: refreshes took 100–110 s with every worker acknowledging, inter-token latency
averaged 43 ms (about 70 ms before), and generated-token logprobs differed from the
trainer's by 0.006 on average (p99 0.14), within the attention q/k/v packing's numerical
noise. With SkyRL Megatron LoRA and delta refresh, four steps on one node: refreshes took
about 18 s (14 s preparing, 4 s refreshing), with the same logprob agreement. On two
`trn2.48xlarge` nodes (TP8 × DP16, one API server), four steps: requests spread evenly across
the 16 replicas, each refresh (about 18 s) prepared once per node with all 128 workers
acknowledging, and logprobs differed from the trainer's by about 0.005 on average. With the
[container image](#container-image) (`b3dc962`) on a new `trn2.48xlarge` from the SDK 2.34.1
DLAMI, without EFA and with checkpoints from a local S3 stand-in: SkyRL-shaped requests returned
one finite logprob per token, `top_k: 20` got HTTP 400 while the engines kept serving, and delta
refreshes to two all-linear rank-8 adapters of Qwen3.8-27B (same architecture) took 118 s and
121 s, about 60 s of each in the CPU merge. All 64 workers applied each version, host memory did
not grow between them, and the replaced version then got 409.
