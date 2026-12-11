# External sampling hardware

SkyRL trains on GPU while sampling runs on a separate server on other hardware.
This page covers the parts that do not depend on that hardware: the design, versions,
the GPU-side launch, network and permissions, and the contract a sampling server must
meet. Implementations:

| Server | Hardware | Guide |
|---|---|---|
| [`vllm_neuron/serve.sh`](vllm_neuron/serve.sh) (stock `vllm serve` with the [`skyrl_sampler`](#skyrl-sampler-plugins-skyrl_sampler) plugins) | AWS Trainium (example profile: Qwen3.6-27B on `trn2.48xlarge`) | [vLLM-Neuron sampling server](vllm_neuron/README.md) |

ART's training loop is unchanged: run `agentcore_rl_toolkit.backends.tinker_api.train`
with `endpoint` set to the SkyRL API, as for any Tinker endpoint. SkyRL forwards each
`sample()` to the external server. The ART config has no serving settings.

## Design and ownership

| Component | Responsibility | Host |
|---|---|---|
| SkyRL `--runtime-role trainer` | Training only; `save_weights_for_sampler` writes the PEFT export to `<checkpoints-base>/<model_id>/sampler_weights/<ckpt>.tar.gz` | GPU |
| SkyRL `--external-inference-url` | The API sends each sample to `/v1/completions` with `model=<model_id>_<ckpt>` | GPU |
| Sampling server | Serves the version a request names, loading new versions from the checkpoints base (see the contract below) | Sampling host |

## SkyRL version and patches

External sampling uses SkyRL `a6c07705` rather than the endpoint's default pin, with three
patches from [`../patches/`](../patches/). The trainer uses SkyRL's Megatron backend with LoRA.

| Patch | Change |
|---|---|
| [`external-sampling.patch`](../patches/external-sampling.patch) | With `--runtime-role trainer`, `save_weights_for_sampler` writes the Megatron LoRA adapter as PEFT files (`save_hf_adapter`, reusing the adapter-sync export, which gathers adapter tensors only) into SkyRL's sampler archive, through cloudpathlib so `s3://` checkpoint bases work. Other backends are rejected in this role |
| [`external-inference-no-local-extract.patch`](../patches/external-inference-no-local-extract.patch) | SkyRL's external-inference client no longer downloads and unpacks each new adapter on the trainer host before forwarding a sample: the request names `<model_id>_<checkpoint_id>`, and the sampling server loads it from the checkpoints base itself. This also removes a race when concurrent first samples extracted the same checkpoint. SkyRL with this patch cannot drive an external vLLM that loads adapters from the trainer's disk (`lora_filesystem_resolver`) |
| [`importance-ratio-padding.patch`](../patches/importance-ratio-padding.patch) | The importance-ratio diagnostic clamps its token count to 1, so a microbatch of padding records (added when a request's records do not divide across data-parallel ranks) reports 0 instead of `NaN`, which ART's training loop rejects. The loss is unchanged |

```bash
git clone https://github.com/NovaSky-AI/SkyRL.git "$SKYRL_DIR"
git -C "$SKYRL_DIR" checkout --detach a6c0770527e08626d25c84a99d3d3e69965936f0
for patch in external-sampling external-inference-no-local-extract importance-ratio-padding; do
  git -C "$SKYRL_DIR" apply "$ART_REPO/src/agentcore_rl_toolkit/backends/tinker_api/skyrl/patches/$patch.patch"
done
```

That revision accepts `tinker>=0.25.0,<0.28.0` clients, so install the `tinker_skyrl`
extra and then a tinker version in that range (tested: 0.27.2). No ART code runs in the
SkyRL process.

## Launch the trainer

On the GPU host, install SkyRL's `megatron` extra in the patched checkout (`SKYRL_DIR`) and use a
trainer-only Megatron LoRA configuration. Transformer Engine needs the environment's NVIDIA
libraries on `LD_LIBRARY_PATH` (every `site-packages/nvidia/*/lib`, and `CUDNN_PATH`). For
Qwen3.6-27B on eight A100 40 GB: `tensor_model_parallel_size` 4 (it has four KV heads),
`lora_config.lora_type` `lora` with `lora.target_modules` `["linear_qkv", "linear_proj"]`
(`canonical_lora` does not support its gated attention), and `merge_lora` false:

```bash
export ART_REPO=/path/to/agentcore-rl-toolkit
export SKYRL_BACKEND_CONFIG=/path/to/trainer-only-megatron.json
export SKYRL_CHECKPOINTS_BASE=s3://BUCKET/skyrl-checkpoints
export SKYRL_EXTERNAL_INFERENCE_URL=http://SAMPLER_PRIVATE_IP:8000
export SKYRL_EXTERNAL_INFERENCE_API_KEY=SHARED_KEY   # the sampler's VLLM_API_KEY
bash "$ART_REPO/src/agentcore_rl_toolkit/backends/tinker_api/skyrl/serve.sh"
```

Start the sampling server as described in its guide.

## Network and permissions

| From | To | Port (default) | How |
|---|---|---|---|
| AgentCore Runtime | ART client's rollout gateway | `gateway_port` in the ART config | Runtime deployed in the client's VPC; security group rule |
| ART client | SkyRL API (GPU host) | `TINKER_PORT` (18080) | Security group rule |
| SkyRL API (GPU host) | Sampling server | 8000 | Security group rule, or a port forward (below) |
| Sampling nodes (multi-node only) | Each other | All TCP | A rule in the sampling nodes' security group naming that same group; never a CIDR range. vLLM's data-parallel coordination (default RPC port 13345, plus ports it chooses) has no authentication |
| GPU host, sampling hosts | S3 checkpoints base | HTTPS | IAM below |

**Private network (default).** When the GPU host can reach the sampling host privately,
for example in the same VPC, bind the sampler to its private address with an API key
(`VLLM_NEURON_BIND_HOST=PRIVATE_IP`, `VLLM_API_KEY=SHARED_KEY`) and give the trainer the
same key as `SKYRL_EXTERNAL_INFERENCE_API_KEY`. Allow inbound TCP 8000 on the sampler only
from the GPU host's security group. Without an API key, the sampler accepts only a
loopback address.

**No private route (fallback).** Across regions or VPCs, keep the sampler on loopback and
forward a port from the GPU host (SSH `-L`, or an SSM port-forwarding session, which
needs `ssm:StartSession` on the sampler instance and the `AWS-StartPortForwardingSession`
document, and `ssm:TerminateSession`). SSM forwards can stall without closing (in one
e2e run, responses were lost for 7.5 minutes), so probe `/health` through the forward
and restart it when a probe times out.

**IAM.** Each identity needs only the following, scoped to one checkpoints prefix and one
runtime. Set `AWS_REGION` to the bucket's region on both hosts.

| Identity | Actions |
|---|---|
| GPU trainer | `s3:GetObject`, `s3:PutObject`, `s3:DeleteObject` on the prefix; `s3:ListBucket` on the bucket, limited to the prefix (cloudpathlib lists before every new write) |
| Sampling host | `s3:GetObject` on the prefix (add `s3:ListBucket` to get 404 rather than 403 for missing checkpoints) |
| ART client | `bedrock-agentcore:InvokeAgentRuntime` and `bedrock-agentcore:StopRuntimeSession` on the runtime |
| Runtime execution role | What the agent reads, such as task data; see the agent's example |

**Simplest: one role for the three hosts.** For a dedicated training job, give the GPU,
sampling and client hosts one EC2 instance role with the union of their actions (replace
BUCKET, PREFIX, REGION, ACCOUNT and RUNTIME_ID). Keep the runtime execution role separate:
AgentCore assumes it, and the agent's sandbox should not hold training permissions.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
     "Resource": "arn:aws:s3:::BUCKET/PREFIX/*"},
    {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::BUCKET",
     "Condition": {"StringLike": {"s3:prefix": "PREFIX/*"}}},
    {"Effect": "Allow",
     "Action": ["bedrock-agentcore:InvokeAgentRuntime", "bedrock-agentcore:StopRuntimeSession"],
     "Resource": ["arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/RUNTIME_ID",
                  "arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/RUNTIME_ID/*"]}
  ]
}
```

Everything stays scoped to this job's prefix and runtime, but every host can do what any
host can: the sampling host could overwrite or delete checkpoints, including the final
training checkpoint, and the GPU and sampling hosts could invoke the runtime. If the
role is shared with unrelated workloads, or you want each host limited to its own
actions, use per-host roles. For the SSM port-forward fallback, also allow
`ssm:StartSession` and `ssm:TerminateSession` (see above).

<details>
<summary>Stricter: per-host policies</summary>

GPU trainer:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
     "Resource": "arn:aws:s3:::BUCKET/PREFIX/*"},
    {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::BUCKET",
     "Condition": {"StringLike": {"s3:prefix": "PREFIX/*"}}}
  ]
}
```

Sampling host:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": "s3:GetObject", "Resource": "arn:aws:s3:::BUCKET/PREFIX/*"}
  ]
}
```

ART client:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow",
     "Action": ["bedrock-agentcore:InvokeAgentRuntime", "bedrock-agentcore:StopRuntimeSession"],
     "Resource": ["arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/RUNTIME_ID",
                  "arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/RUNTIME_ID/*"]}
  ]
}
```

Attach each to that host's own role. If several hosts must share a role that you cannot
narrow, scope bucket policy statements with `aws:userid` (`ROLE_ID:INSTANCE_ID`) instead.

</details>

Both hosts use one S3 location, SkyRL's checkpoints base: `SKYRL_CHECKPOINTS_BASE` on the
GPU host and `ART_TRAINER_CHECKPOINTS_URI` on the sampler. SkyRL also stores training
checkpoints (`save_state`) under it.

## SkyRL sampler plugins (`skyrl_sampler`)

[`skyrl_sampler/`](skyrl_sampler/) makes stock `vllm serve` a sampling server that meets the
[contract](#sampling-server-contract) on any serving hardware, through vLLM's
`--middleware skyrl_sampler.ModelResolver` and `--worker-extension-cls skyrl_sampler.WeightRefreshWorker`,
without patching vLLM. It refreshes LoRA updates into the resident weights, so workers keep their
parameter objects and compiled graphs. A hardware folder such as [`vllm_neuron/`](vllm_neuron/)
supplies the launcher and serving profiles and puts this folder on `PYTHONPATH`, which adds only
the name `skyrl_sampler`. Its settings are environment variables, documented in
[`vllm_neuron/serve.sh`](vllm_neuron/serve.sh).

| File | Contents |
|---|---|
| [`skyrl_sampler/__init__.py`](skyrl_sampler/__init__.py) | The package vLLM loads: `--middleware skyrl_sampler.ModelResolver` and `--worker-extension-cls skyrl_sampler.WeightRefreshWorker`, without patching vLLM |
| [`config.py`](skyrl_sampler/config.py) | Settings (`ART_BASE_CHECKPOINT`, `ART_MERGED_CHECKPOINTS_DIR`, `ART_TRAINER_CHECKPOINTS_URI`, `ART_WEIGHT_REFRESH_*`) and shared names |
| [`merge.py`](skyrl_sampler/merge.py) | Delta and full LoRA merges on CPU, by base checkpoint tensor name |
| [`prepare.py`](skyrl_sampler/prepare.py) | S3 download, merge and validation, run once per node as a child process of the node's leader worker; cleanup of replaced versions |
| [`worker.py`](skyrl_sampler/worker.py) | The worker extension: checks a prepared checkpoint against the resident model, stages each worker's shard and copies it into the resident device tensors |
| [`neuron.py`](skyrl_sampler/neuron.py) | Weight loading and serving-mode checks for vLLM-Neuron models, the only platform-specific module. Another vLLM platform provides a module with the same functions and a `WeightRefreshWorker` subclass whose `loader` is that module, passed to `--worker-extension-cls` |
| [`middleware.py`](skyrl_sampler/middleware.py) | The API server middleware: model-name resolution, API-key check, rollout routing and the single-flight refresh across every node |

The modules contain no model-specific code. The contract is the base checkpoint's own tensor
names: the adapter must name them (`base_model.model.<module>.lora_{A,B}.weight` for each
`<module>.weight` in `model.safetensors.index.json`), as Megatron-Bridge exports do, and the
resident model's `load_weights` decides how they are packed and sharded. Adapters
naming other tensors, or using DoRA, biases, `modules_to_save` or per-module rank or alpha
patterns, fail preparation and leave the old version serving.

A sampling request naming a new version starts one refresh. Each node downloads
SkyRL's sampler archive, checks the adapter files and merges them on CPU into its own
original base while the old version remains available. In the default delta mode the merge
covers only the adapter's target tensors, computed exactly as PEFT's `merge_and_unload`; workers then
shard and replace only the parameters those tensors fill. Which base tensors each parameter
is computed from is captured by running the model's own `load_weights` on meta tensors: its
checkpoint mappings, plus the tensors it reads to build fused or reordered parameters (such as
Qwen3.5's `[q, k, v]` and gate projections). The delta load runs `load_weights` again with only
the delta's tensors real. A delta must fill
whole parameters and replace every parameter an earlier delta changed, in 16- or 32-bit float.
A delta that a worker's resident model cannot apply falls back to a full merge: every worker checks
the prepared checkpoint against its model (serving mode, captured mappings) before requests are
blocked. A full merge writes a complete checkpoint in the base's layout, rewriting only the shards
that hold target tensors and hard-linking the rest from the base. In either mode: one worker per node (rank 0 of the
node's first data-parallel engine, from vLLM's own numbering) runs `python -m skyrl_sampler.prepare` as a
child process, so each node runs one `vllm serve` per merged-checkpoints directory, and the API server polls every worker until all nodes report the merged
checkpoint ready. Every update is merged with that same base, never with earlier
merged weights. The server then blocks new requests, drains existing responses
(aborting any still running after 30 minutes and logging `weight_refresh_aborted`),
clears caches, stages every worker's shard from its node's copy, copies and reads
back every parameter, and advertises the new version only after all replicas
acknowledge. Waiting requests for that version then proceed. Each node then deletes
its previous merged checkpoint under the merged-checkpoints directory; the immutable base is never
deleted. Each refresh logs a `weight_refresh` JSON line with preparation and refresh
timings and the nodes that prepared it.

Preparation and staging failures leave the old version available, and a later request
retries. A failure while workers copy the weights leaves serving unavailable (HTTP 503)
until restart. Architecture, tokenizer, and serving-shape changes require restart.
Merging needs only torch and safetensors; no model class, Transformers or PEFT is loaded.

## Sampling server contract

- **Name resolution:** `<model_id>_<ckpt>` is split at each `_`; exactly one
  `<model_id>/sampler_weights/<ckpt>.tar.gz` must exist under the checkpoints base,
  otherwise the request fails with 404. Each archive contains `adapter_config.json`
  (`peft_type: LORA`) and `adapter_model.safetensors`, and may be at most 4 GiB.
- **Immutable versions:** a sampling client created before an update cannot silently
  receive newer weights. The server holds one resident copy: it serves the newest
  version and rejects requests naming a version it replaced (HTTP 409).
- **Waiting, not failing:** requests for a version being activated wait for it,
  because SkyRL's client does not retry. SkyRL's external client times out a sample
  request after 300 s without a response, so loading a new version plus the first
  reply must fit in that window (about 140 s in the Qwen3.6-27B example on Trn2, more with a
  cold page cache).
