---
title: SageMaker backend setup
description: Train an AgentCore Runtime-deployed agent with Amazon SageMaker Training Sessions — no local GPUs required.
---

This doc describes how to train an AgentCore Runtime-deployed agent with
**Amazon SageMaker Training Sessions**. Unlike the
[slime](/agentcore-rl-toolkit/guides/slime-backend-setup/) /
[verl](/agentcore-rl-toolkit/guides/verl-backend-setup/) backends, there is
**no GPU cluster required for the training**: SageMaker hosts the policy weights,
the sampler, and the optimizer behind an SDK, and the RL loop itself runs as a
plain Python process on a small EC2 box.

The host does need to be network-reachable *from* your ACR runtime, so a laptop
does not work with this setup — see [Networking](#networking) before you deploy.

The loop is implemented in-repo at
[`src/agentcore_rl_toolkit/backends/sagemaker/`](https://github.com/awslabs/agentcore-rl-toolkit/tree/main/src/agentcore_rl_toolkit/backends/sagemaker)
and is driven by a single YAML config:

| File | Role |
|---|---|
| `train_grpo.py` | The GRPO training loop: rollout → advantages → `forward_backward` → `optim_step` → rebind sampler. |
| `config.py` / `config.yaml.example` | Typed config dataclass and a template to copy. |
| `rollout.py` | One ACR rollout: create gateway session, invoke the agent over HTTP with `AgentCoreHttpClient`, await its result, drain trajectories. |
| `datum.py` | Converts a gateway `TraceRecord` (+ advantage) into a SageMaker training datum. |
| `prepare_datasets/` | Dataset preprocessing scripts (GSM8K). |

Token capture uses the same in-repo
[rollout gateway](https://github.com/awslabs/agentcore-rl-toolkit/tree/main/src/agentcore_rl_toolkit/rollout_gateway)
as the verl backend. The SageMaker-specific seam is
`SageMakerSdkBackend`
([`rollout_gateway/sampling_backends/sagemaker_sdk.py`](https://github.com/awslabs/agentcore-rl-toolkit/blob/main/src/agentcore_rl_toolkit/rollout_gateway/sampling_backends/sagemaker_sdk.py)),
a `token_ids -> token_ids + logprobs` sampling backend over the SageMaker
`SamplingClient`.

## Prerequisites

- Python 3.12 and [`uv`](https://docs.astral.sh/uv/). No local GPU required.
- AWS credentials with permission to invoke an AgentCore Runtime and create
  SageMaker training sessions.
- An AgentCore Runtime deployment of an `AgentCoreRuntimeApp` agent, such as
  [`examples/strands_math_agent/rl_app.py`](https://github.com/awslabs/agentcore-rl-toolkit/blob/main/examples/strands_math_agent/rl_app.py).
  Save the resulting **runtime ARN** (`agent_runtime_arn` below). The
  agent reads `base_url`, `model_id`, and `api_key` from the payload's
  `_config` field (`config.get("api_key") or "EMPTY"`) — the gateway keys token
  capture off the api-key / Bearer slot — and returns `{"reward": <float>}`.
- SageMaker resources: an execution **role ARN**, an S3 **output path** for
  checkpoints, a **model package group ARN** for saved states, and the **hub
  content ARN** of the base model you want to fine-tune.
- An EC2 instance in a VPC to run the loop on, with the ACR runtime deployed into
  the same VPC. See [Networking](#networking).

## Networking

The training loop hosts the rollout gateway itself. `train_grpo.py` starts a
[`ThreadedGatewayServer`](https://github.com/awslabs/agentcore-rl-toolkit/blob/main/src/agentcore_rl_toolkit/rollout_gateway/server.py)
bound to the host's primary private IP, then passes the resulting
`http://<private-ip>:<port>/v1` to the agent as `base_url` in the `_config`
payload field. Every model call the agent makes is therefore an **inbound connection
from the ACR runtime to your host** — the reverse of the direction people usually
expect. Rollout results come back out-of-band through S3, but sampling does not.

That gives three requirements:

1. **The ACR runtime must be in VPC mode, in a VPC that routes to the loop host.**
   ACR deploys to the public internet by default, which cannot reach a private IP.
   For the Math agent, use the VPC deployment commands in its
   [README](https://github.com/awslabs/agentcore-rl-toolkit/blob/main/examples/strands_math_agent/README.md#deploy-with-the-agentcore-cli).
2. **The host's security group must allow inbound TCP on the gateway port** from
   the runtime's subnets or security group.
3. **Pin the port.** `gateway_port` defaults to `0`, which binds an OS-assigned
   ephemeral port — fine for a wide-open security group, but it makes a narrow
   inbound rule impossible, since the port changes every run. Set `gateway_port`
   to a fixed value and open exactly that port.

**A laptop will not work.** It has no address the ACR runtime can dial, so every
sampling call fails and each rollout ends up scored `0.0` (`run_one_rollout()`
logs the failure and returns a zero reward rather than raising, so this shows up
as a run that trains on nothing rather than as a crash). Run the loop on an EC2
instance in the VPC instead. The "no GPUs" claim is about the instance's size, not
its location — a small CPU box is plenty.

The gateway serves plain HTTP with no TLS, and the api-key slot carries the
per-rollout session id rather than a secret, so keep it on private subnets and
scope the security group tightly.

## Installation

```bash
cd /path/to/agentcore-rl-toolkit
uv venv --python=3.12
source .venv/bin/activate

uv pip install "sagemaker-train>=1.27"  # SageMaker Training Sessions SDK
uv pip install -e ".[rollout,gateway]"  # rollout client and token capture
uv pip install wandb                    # optional, for training curves
```

## Prepare data

The dataset is a Parquet or JSONL file with a single **`payload`** column /
field. Each row's `payload` is forwarded **verbatim** (plus the `_config`
field) as the dict your `@app.entrypoint` function receives — no trainer-side tokenization, no
prompt column. Put every per-rollout field your agent needs (prompt,
ground-truth answer, task IDs, resource URIs) inside `payload`.

Preprocessing scripts live in
[`prepare_datasets/`](https://github.com/awslabs/agentcore-rl-toolkit/tree/main/src/agentcore_rl_toolkit/backends/sagemaker/prepare_datasets).

## Configuration

Copy the template and fill in the required ARNs:

```bash
cd src/agentcore_rl_toolkit/backends/sagemaker
cp config.yaml.example config.yaml
```

Required — training fails fast without these:

| Key | Purpose |
|---|---|
| `role_arn` | SageMaker execution role. |
| `base_model_arn` | Base model to fine-tune, e.g. `arn:aws:sagemaker:<region>:aws:hub-content/SageMakerPublicHub/Model/<model-name>`. Also passed to the agent as `model_id`. |
| `s3_output_path` | S3 prefix for model checkpoints. |
| `model_package_group_arn` | Model package group that saved states / weights land in. |
| `agent_runtime_arn` | Your deployed AgentCore Runtime agent. |
| `dataset_path` | Training Parquet/JSONL file. |

The rest, grouped as in `config.yaml.example`:

```yaml
region: "us-east-1"

# --- LoRA ---
lora_rank: 32
lora_alpha: 64
resume_from_model_package: ""   # model package ARN to resume optimizer+adapter from

# --- Training ---
batch_size: 32               # prompts per global step
responses_per_prompt: 4      # GRPO group size (K)
learning_rate: 1.0e-5
max_context_tokens: 32768    # gateway-enforced context budget per session
max_new_tokens: 8192
temperature: 1.0
epochs: 1
loss: ppo                    # ppo | importance_sampling | cispo

# --- Dataset ---
max_prompts: 0               # 0 = use all

# --- Evaluation ---
eval_dataset_path: "/path/to/test.parquet"
eval_every: 10               # 0 = only at the end
eval_max_prompts: 0
eval_temperature: 0.0

# --- Gateway ---
gateway_port: 0              # 0 = OS-assigned; pin it to open a narrow inbound
                             # security-group rule (see Networking)
history_mode: linear         # default; heals re-tokenization drift so each branch of
                             # the session tree is one record (an append-only rollout is one record)
chat_template_kwargs: {}     # passed to apply_chat_template, e.g. {enable_thinking: false}

# --- Checkpointing ---
save_every: -1               # -1 = only at the end
save_weights_at_end: false   # also publish an inference-ready model package
train_op_timeout: 600.0      # seconds to wait on each forward_backward / optim_step / save
max_budget_usd: null         # train_grpo only: checkpoint and stop once BillableTokenUsage at list price reaches this

# --- Rollout ---
max_rollout_time: 1800.0     # per-rollout deadline, seconds
acr_tps_limit: 5             # AgentCore invoke TPS ceiling (per-account limit is 25)

# --- Logging ---
wandb_project: ""            # empty = console only
wandb_run_name: ""           # defaults to the SageMaker training session name
rollout_log_path: ""         # JSONL of per-rollout diagnostics; auto-named if empty
```

## Launch training

```bash
cd src/agentcore_rl_toolkit/backends/sagemaker
python train_grpo.py --config config.yaml
```

## What the loop does

Per global step, `train_grpo.py`:

1. **Rollout** — pops `batch_size` payloads; for each, runs `responses_per_prompt`
   ACR rollouts concurrently. Each rollout gets a fresh UUID used as the ACR
   `runtimeSessionId`, the gateway capture session id, and the `api_key` — so one
   id ties the container, the trajectory, and the result together.
2. **Capture** — the agent's OpenAI/Anthropic calls go to the gateway
   (`base_url`), which renders messages to tokens, samples through the SageMaker
   `SamplingClient`, and records token ids, logprobs, and a loss mask per turn.
3. **Reward** — the agent returns `{"reward": ...}`, which the loop fetches over
   HTTP (`max_rollout_time`) and stamps onto the trajectory. A timeout, an ACR
   error, an agent exception, or a missing/non-numeric reward all score
   **0.0** and are logged rather than raised — one bad rollout never kills a run.
4. **Advantages** — rewards are centered and normalized within each GRPO group;
   every trajectory-tree leaf becomes one datum (multi-turn agents and
   sub-agent forks yield several datums per rollout). Datums with an empty or
   all-zero loss mask are dropped; a step with no valid datums is skipped.
5. **Update** — `forward_backward(datums, loss_fn=<loss>)` then
   `optim_step(AdamParams(learning_rate=...))`.
6. **Rebind** — `save_weights_and_get_sampling_client()` returns a *new* sampling
   client, which is swapped into `SageMakerSdkBackend` so the next step samples
   on-policy. In-flight generations finish against the old weights.

Evaluation runs every `eval_every` steps (and once at the end) over
`eval_dataset_path` at `eval_temperature`, logging `eval/accuracy`. Checkpoints:
`save_state()` every `save_every` steps and once at the end, returning a model
package ARN you can feed back as `resume_from_model_package`; set
`save_weights_at_end: true` to also publish an inference-ready model package.

Metrics go to the console and, if `wandb_project` is set, to Weights & Biases:
`sampler/mean_reward`, `sampler/num_datums`, `time/rollout`, `time/train`,
`eval/accuracy`, plus the SDK's own `train/*` metrics.

## Budget

Set `max_budget_usd` to stop a run at a dollar amount. After every step the loop reads the session's billed tokens
(`DescribeTrainingSession`), prices them at the model's public list price, and logs the spend and the projection
for the whole run:

```text
step 12 | spent $3.1200 | projected $26.0000 for 100 steps | budget $25.0000
```

- At 80% of the budget the line is logged once as a warning, ending `| 80% of budget used`.
- At 100% the loop saves a checkpoint with `save_state()`, logs
  `Stopping: spent $S of the $B budget after N steps; resume from <model package ARN>`, and exits cleanly.
  Resume with `resume_from_model_package` set to that ARN.
- When the run ends, at the budget or not, the loop stops the session first, so nothing more is billed. It then
  reads the session's usage for up to 5 minutes, because the counter updates about once a minute and the last step
  may not be counted yet, and logs `Final spend: $S at list price`. If the count is still changing after 5 minutes it
  logs `Spend so far: $S at list price; usage was still being counted after 300 s, so the bill can be higher`.
- With `wandb_project` set, `budget/spent_usd` and `budget/projected_usd` are logged every step.

Prices are looked up before the session is created, so a run fails at once and costs nothing when the AWS Price List
can't be reached (the role needs `pricing:GetProducts`) or has no list price for the model yet; the error says which.
Leave `max_budget_usd` unset (`null`) to turn the check off.

Recommendations:

- **Set `max_budget_usd` at about 90% of what you can spend.** The check runs after each step, so the step that
  crosses the budget completes and is billed before the loop stops.
- **Plan the budget from an estimate.** A `sagemaker-train` release that includes `sagemaker.train.budget` has
  `estimate_cost()`, which gives the most a run can cost before launch, and `TrainingClient.run_pilot()`, which
  samples your first few prompts on the session without training, so you see real response lengths. Pass the pilot
  to `estimate_cost(pilot=...)` for a range. For an agent loop, treat the projection after the
  first few steps as the estimate: an agent calls the model several times per rollout, which an estimate made
  before launch cannot see.
- **Read the projection, not only the spend.** It assumes later steps cost what the steps so far cost on average.
  If answers grow as training runs, the projection rises; act on it before the budget stop does.
- Spend counts only the training session's tokens. The agent runtime, the rollout environment, and any model your
  agent calls outside the session bill separately.
- Spend uses public list prices. Credits, discounts and private pricing are not applied, so if you pay less, your
  bill is lower than the spend shown and the budget stops early.
- The budget is a planning tool that runs in this open-source loop in your account. It is not a guarantee of your
  bill.

## Notes and current limits

- **Rewards are agent-side.** The agent returns a scalar `{"reward": ...}` from
  its `@app.entrypoint`; there is no trainer-side reward model.
- **LoRA only.** Sessions are created via `create_lora_training_client`
  (`lora_rank` / `lora_alpha`); full fine-tuning is not exposed here.
- **GRPO only.** `train_grpo.py` is the only algorithm implemented; `loss`
  selects the surrogate (`ppo`, `importance_sampling`, `cispo`). For a different
  algorithm, write your own loop using SageMaker training APIs.
  `trace_record_to_datum()`, and the gateway assembly are all reusable as-is.
- **Single process, one gateway.** The loop is a single asyncio process serving
  one gateway on a background thread — it scales by ACR concurrency, not by local
  hardware.
