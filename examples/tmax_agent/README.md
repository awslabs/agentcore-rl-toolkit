# Terminal agent on AgentCore

This example hosts [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)
on AgentCore Runtime to solve and evaluate Harbor tasks
(e.g., [TMax](https://hub.harborframework.com/datasets/tmax/TMax-15K-Harbor/latest)).
The agent harness and the code it executes run in separate sessions, so task code does not
inherit the harness's access to the model gateway or verifier storage.

For training with verl, see [Training with verl](#training-with-verl).

## Architecture

Each rollout uses two AgentCore Runtime sessions:

- **Trusted harness:** runs the agent loop, calls the model endpoint, and
  controls when grading begins. It holds the model credentials and S3
  permissions needed to deliver the verifier.
- **Task sandbox:** runs model-generated commands in the task's environment.
  It has its own IAM role and security group, with no model gateway access
  or S3 read IAM permissions.

```mermaid
flowchart LR
    gateway["Model gateway<br/>Accepts traffic from harness security group"]
    s3[("S3 verifier bundles<br/>Harness role authorizes download")]

    subgraph trusted["Harness AgentCore runtime session"]
        harness["mini-swe-agent harness<br/>Trusted IAM role and security group"]
    end

    subgraph task["Task AgentCore runtime session"]
        sandbox["sandboxd executes untrusted code<br/>Strict IAM role and security group<br/>No gateway access or S3 IAM permissions"]
        verifier["Verifier runs against task files<br/>/tests/test.sh"]
    end

    harness <-->|Model turns| gateway
    harness -->|"During agent loop: commands via AgentCore API"| sandbox
    sandbox -->|Command output| harness
    harness -.->|"After agent loop: send presigned URL and execute tests"| verifier
    s3 -.->|"Download via presigned URL"| verifier
    verifier -.->|Reward and logs| harness
```

The evaluation driver starts a rollout in the trusted harness session.
The harness starts a fresh task session and sends
the agent's bash commands to sandboxd through the Sandbox SDK. Command output
returns to the agent for the next model turn. Each command runs in a new
shell; task files persist across turns.

The task sandbox initially contains the task environment, while its verifier
stays in S3. After the agent loop ends, the harness issues a short-lived
presigned URL and instructs the sandbox to download and run the original
tests against the agent's work. The URL, tests, and grading feedback stay out
of the model conversation. The harness returns the reward and trajectory to
the evaluation driver, and both sessions are cleaned up.

Separating the sessions keeps infrastructure permissions outside untrusted
task code. Delaying verifier delivery also reduces opportunities for reward
hacking through access to tests or grading feedback during the agent loop.
The verifier still runs in the task sandbox, so this does not prevent
deliberate grader tampering.

## Harness settings

Each task may set `command_timeout` (default 300 seconds), `max_steps`
(default 64), and `max_format_errors` (default 3), the number of consecutive
format errors, including responses cut off by the output token limit, that end
the rollout with `RepeatedFormatError`; `0` disables the limit. Commands are
also bounded by the remaining `agent_timeout`.
Setting `grade_unsubmitted` to `false` scores rollouts that end without a
submission as `0.0` without running the verifier, leaving its `verifier_*`
record fields null; by default, every rollout is graded.
The harness returns a scalar `reward`, including `0.0` and an `error` when
session execution or verification fails.

The harness forwards `_config.sampling_params` to the model client. Omitted
sampling fields inherit the model endpoint's defaults, including the rollout
gateway's per-session training or evaluation settings. The standalone evaluator
explicitly requests 16,384 output tokens per call, temperature 0.7, and top-p 0.95.

## Observability

Each rollout ends with one JSON line in the harness runtime log:

| Field | Value |
|---|---|
| `event` | `tmax_rollout` |
| `task_id`, `session_id`, `source` | Task and sandbox session |
| `reward`, `stop_reason`, `error`, `steps`, `duration_s` | Outcome |
| `format_errors`, `final_format_errors` | The agent's format-error messages (the `<error>` line, else the first line), all and in the final run of consecutive format errors |
| `verifier_exit_code`, `verifier_timed_out`, `verifier_stdout`, `verifier_stderr` | Verifier result |
| `trace_id` | Trace of this rollout in `aws/spans` |

`steps` counts model calls whose response parsed, while `max_steps` counts every
model call, including format errors. A rollout that stops with `LimitsExceeded`
therefore has `steps + len(format_errors) == max_steps`.

CloudWatch Logs Insights reads these fields directly:

```
filter event = 'tmax_rollout'
| stats count() as n, avg(reward) as mean_reward, avg(duration_s) as seconds by stop_reason
```

The harness also emits spans to `aws/spans`, which requires CloudWatch
Transaction Search and the harness role's trace permissions:

| Span | Attributes |
|---|---|
| `tmax.rollout` | `tmax.task_id`, `session.id`, `tmax.reward`, `tmax.stop_reason`, `tmax.error`, `tmax.steps` |
| `litellm_request` | Model and token usage; message content is not recorded |
| `tmax.exec` | `tmax.command`, `tmax.exit_code`, `tmax.timed_out`, `tmax.output` |
| `tmax.verify` | `tmax.verifier.exit_code` or `tmax.verifier.timed_out` |

To trace a single rollout, follow
[check-cloudwatch-session-logs](../../.agents/skills/check-cloudwatch-session-logs/SKILL.md)
with its `session_id` or filter `aws/spans` on `traceId`.

## Run

Provide a model endpoint that supports OpenAI Chat Completions tool calls
and is reachable from the harness session. Fill in a copy of
[`config.example.toml`](config.example.toml) with an ECR repository using
immutable tags, a verifier bucket, VPC subnets, and separate execution roles
and security groups:

| Role | Required access |
|---|---|
| Both | Pull from this ECR repository; write their AgentCore logs |
| Harness | Invoke/stop this example's task runtimes; `GetObject` on `tmax/verifiers/*`; [traces](#observability): `xray:PutTraceSegments`, `xray:PutTelemetryRecords`, `xray:GetSamplingRules`, `xray:GetSamplingTargets`, and `cloudwatch:PutMetricData` in namespace `bedrock-agentcore` |
| Task | No S3 read or runtime invocation IAM permissions |

On the model host's security group, allow traffic from the harness security
group only. For training gateways that choose their listening port dynamically,
allow TCP ports 0–65535 from that group. Keep the task security group separate
from the cluster's internal-traffic group. The subnets need routes to AgentCore
APIs, S3, and package repositories; the task security group needs no inbound
rules for commands sent through AgentCore.

Use a host with ARM64 Docker build support and Debian/Ubuntu-based task
images. Authenticate Docker to the ECR repository; the deploying identity
also needs `iam:PassRole` for both execution roles.

From the repository root, install the example and download the selected tasks:

```bash
uv sync --project examples/tmax_agent --group dev

uv run --no-project --python 3.12 --with harbor==0.23.0 \
  python examples/tmax_agent/download.py \
  --subset /path/to/tasks.json --output /path/to/task-data
```

Pass a task selection JSON via `--subset`. Its `tasks` entries specify
`package.org.name`, `package.name`, and `content_hash` to pin each Harbor
task version.

Build and deploy the harness and task environments, then evaluate against
your model endpoint:

```bash
cp examples/tmax_agent/config.example.toml /path/to/config.toml
# Fill in the account, roles, subnet and security group before continuing.

uv run --project examples/tmax_agent python examples/tmax_agent/prepare.py \
  --config /path/to/config.toml \
  --output examples/tmax_agent/manifest.json \
  /path/to/task-data/TASK_NAME

uv run --script examples/tmax_agent/deploy.py \
  --config /path/to/config.toml \
  --manifest examples/tmax_agent/manifest.json

uv run --project examples/tmax_agent python examples/tmax_agent/evaluate.py \
  --manifest examples/tmax_agent/manifest.json \
  --base-url http://MODEL_HOST:8000/v1 \
  --model-id YOUR_MODEL_ID \
  --output /path/to/results.json --concurrency 2
```

Pass one or more downloaded task directories to `prepare.py`.
Evaluation saves rewards, trajectories, and verifier output to `--output`.

Deployment uses `uv run --script` to install a boto3 version with custom-port
support independently of the evaluation environment's aiobotocore constraints.

`pyproject.toml` covers only the local tooling dependencies (`prepare.py`,
`evaluate.py`). The harness runtime gets its dependencies, including the
toolkit's `[core]` extra, from the [`Dockerfile`](Dockerfile), so deploy the
harness with `deploy.py` rather than packaging this directory with
`pyproject.toml` as its dependency list.

Task images run sandboxd on port 11000, leaving port 8080 available to the
task's services.
See the [custom serving port guide](../sandbox_quickstart/README.md#use-a-different-serving-port)
for AgentCore's port constraints.

## Training with verl

Install the [verl Megatron dependencies](../../src/agentcore_rl_toolkit/backends/verl/README.md#megatron-engine)
on every Ray node. After deploying the harness and task environments, provide
separate training and evaluation Parquet files with `payload.task` and a
chat-format `prompt`, following the
[dataset contract](../../src/agentcore_rl_toolkit/backends/verl/README.md#dataset-contract-the-payload-column).

From the repository root, with the training environment active on the Ray
head node, set the paths, harness Runtime ARN, and allocated resources:

```bash
export TRAIN_DATA_PATH=/path/to/tmax_train.parquet
export VAL_DATA_PATH=/path/to/tblite2_eval.parquet
export AGENT_RUNTIME_ARN=arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/HARNESS
export CHECKPOINT_DIR=/path/to/checkpoints
export NNODES=YOUR_NODE_COUNT GPUS_PER_NODE=YOUR_GPUS_PER_NODE
bash examples/tmax_agent/train/verl/megatron_lora_sync_grpo.sh
```

Training parameters are in [`megatron_lora_sync_grpo.sh`](train/verl/megatron_lora_sync_grpo.sh);
rollout settings are in [`agentcore_agent.yaml`](train/verl/agentcore_agent.yaml).

[`megatron_lora_async_grpo.sh`](train/verl/megatron_lora_async_grpo.sh) trains asynchronously
on separate trainer and rollout nodes, with DAPO group filtering. Set `TRAIN_NNODES` and
`ROLLOUT_NNODES` instead of `NNODES`.
