# Training the tmax agent with slime

This recipe trains a model with GRPO in [slime](https://github.com/THUDM/slime) on
Terminal-Bench 2.0 tasks that run on AgentCore microVMs, using the tmax harness in
[`examples/tmax_agent`](../../README.md). It can run the same training twice to measure
[look-ahead pre-open](../../../../designs/sandbox_lookahead_preopen.md): once with
pre-open and once without.

Each step is one shell script, run by hand from any directory:

| Step | Script | Runs on | What it does | Typical time |
|---|---|---|---|---|
| 0 | `env.sh` | — | Your settings, read by every step | — |
| 1 | `01_download.sh` | build host | Download the pinned tasks of both subsets | 2–5 min |
| 2 | `02_prepare.sh` | build host | Build and push the harness and task images; upload verifiers | 1–3 h for 61 tasks |
| 3 | `03_deploy.sh` | build host | Create the harness Runtime and one Runtime per task | 20–60 min |
| 4 | `04_build_data.sh` | build host | Write `train.jsonl` and `test.jsonl` for slime | seconds |
| 5 | `05_train.sh` | slime container | Train, with `PREOPEN=1` or `PREOPEN=0` | about 2–3 h per run |
| 6 | `06_summarize.sh` | build host | Summarize and compare runs | 1 min |
| 7 | `07_cleanup.sh` | build host | Delete the Runtimes | 2 min |

Steps 2 and 3 skip what already exists: images whose tag is in ECR, and Runtimes that
already have the same name. After a failure, fix the cause and run the same step again.
Because step 3 adopts any Runtime named `<name>_<task_id>`, choose a `name` in `config.toml`
that no other deployment in the account and Region uses.

## Prerequisites

- **Build host.** Docker with `buildx` and `linux/arm64` support (an x86 host builds through
  QEMU emulation), Go 1.24+ (in `PATH` or at `~/.local/go/bin`),
  [`uv`](https://docs.astral.sh/uv/), the AWS CLI, and credentials for the
  [operator policy](#operator-steps-13-67).
- **Training node.** One node with 8 GPUs, inside the VPC that the Runtimes use, running
  the slime container (`slimerl/slime`) with this checkout installed in editable mode
  (`pip install -e '.[rollout,gateway]'` from the repository root). The node's role needs the
  [trainer policy](#trainer-step-5).
- **AWS resources.** An ECR repository with immutable tags, an S3 bucket for verifiers, two
  execution roles (harness and task), and VPC subnets and security groups, all listed in
  `config.toml` ([`config.example.toml`](../../config.example.toml)). The
  [AWS setup](#aws-setup) section has the exact policies and network rules.
- **Model.** Hugging Face weights plus a Megatron `torch_dist` checkpoint of the same model.
  The defaults are sized for Qwen3-4B.

## Step 0: settings

```bash
cp examples/tmax_agent/train/slime/env.example.sh examples/tmax_agent/train/slime/env.sh
$EDITOR examples/tmax_agent/train/slime/env.sh
```

`env.sh` is git-ignored. To use a different file, set `ENV_FILE=/path/to/env.sh` for each step.
The settings you must change are `TMAX_CONFIG`, `WORK_DIR`, `HF_CHECKPOINT`,
`REF_CHECKPOINT` and `GATEWAY_HOST`. Every other setting has a working default, explained in
the file.

`WORK_DIR` collects everything the steps produce:

```
$WORK_DIR/
  tasks/<task_id>/        step 1: downloaded Harbor tasks
  manifest.json           step 2 writes, step 3 adds Runtime ARNs
  prepare.log deploy.log  step 2 and 3 logs
  data/{train,test}.jsonl step 4
  runs/<tag>_<time>/      step 5: agentcore.yaml, train.log, ckpt/; step 6 adds summary.json
```

## Step 1: download the tasks

```bash
bash examples/tmax_agent/train/slime/01_download.sh
```

This downloads the tasks listed in `SUBSET_TRAIN` and `SUBSET_TEST` at their pinned content
hashes. By default these are the Terminal-Bench 2.0 microVM subsets: 45 training tasks and 16
test tasks. [LIMITATIONS.md](../../LIMITATIONS.md#terminal-bench-20) explains why the other
28 Terminal-Bench 2.0 tasks are left out.

**Check:** the script prints the number of task directories, which must match the number
of tasks the subsets list.

## Step 2: build the images

```bash
bash examples/tmax_agent/train/slime/02_prepare.sh
```

For each task, `prepare.py` builds the task's own `environment/Dockerfile` for `linux/arm64`
with sandboxd added, pushes the image to ECR, and uploads the task's `tests/` to S3 as its
verifier. The build context never contains `tests/` or `solution/`. `PREPARE_JOBS` images
build at once. A task whose build fails is recorded and skipped; the others continue.

**Check:** the script ends with `Built N task(s); M failed.` and lists each failure.
`$WORK_DIR/prepare.log` has the full build output. A failed task is simply left out of
later steps. To retry it, fix the cause and rerun the step; finished images are reused.

## Step 3: deploy the Runtimes

```bash
bash examples/tmax_agent/train/slime/03_deploy.sh
```

This creates or updates the harness Runtime (`<name>_harness`) and one task Runtime per built
task (`<name>_<task_id>`), all in VPC mode and on platform version V2, and waits until each is
READY. `DEPLOY_JOBS` task Runtimes deploy at once, and control-plane calls are rate-limited to
1 per second.

**Check:** the script prints the harness ARN and `Task Runtimes: N READY, 0 missing`, and
exits non-zero if any Runtime is missing.

**Optional smoke test.** Before training, run one task end to end against any
OpenAI-compatible endpoint, using [`evaluate.py`](../../evaluate.py) (see the
[tmax README](../../README.md#run)).

## Step 4: build the datasets

```bash
bash examples/tmax_agent/train/slime/04_build_data.sh
```

Each row holds the task instruction as the prompt, and `metadata.payload.task` holds the task's
manifest entry, including its `runtime_arn`. Training rows have their agent time budget capped
at `AGENT_TIMEOUT_CAP` and their turns at `MAX_STEPS`, and the tasks in `EXCLUDE_TRAIN` are
left out. A synchronous GRPO step waits for its slowest rollout, so these limits bound step
time. Test rows keep their own timeouts and the harness's turn limit.

**Check:** the script prints the row count of each file and any subset task skipped because
it was not deployed.

## Step 5: train

Run inside the slime container on the training node, from the repository root:

```bash
PREOPEN=1 bash examples/tmax_agent/train/slime/05_train.sh   # look-ahead pre-open
PREOPEN=0 bash examples/tmax_agent/train/slime/05_train.sh   # baseline
```

The script writes `agentcore.yaml` for the slime backend into the run directory, including
`CHAT_TEMPLATE_KWARGS` for the gateway's renderer when set, starts a local Ray cluster, and
submits `slime/train.py`. Four GPUs train and four serve rollouts
(`ACTOR_GPUS`, `ROLLOUT_GPUS`). It stops any Ray cluster or SGLang server already running on
the node. To compare the two arms, run them one after the other with the same settings.

If training or the weight update runs out of GPU memory, lower `CONTEXT_LENGTH` (the longest
sequence sets the peak: slime puts a sample longer than `--max-tokens-per-gpu` alone in its own
micro-batch, so lowering that cap alone does not help) and `SGLANG_MEM_FRACTION`.

Notes:

- slime resumes after the loaded checkpoint iteration. A base checkpoint loads as iteration
  0, so `NUM_ROLLOUT=7` runs steps 1–6.
- With `RUN_EVAL=1` (the default), the test split is evaluated once, after the last step.
- `PREOPEN=1` adds the `sandbox_preopen` block and `LookaheadDataSource`. Each rollout then
  logs `[agentcore] preopened=… preopen_wait_s=… preopen_idle_s=…`. A pre-opened session is
  replaced once it has waited longer than its task Runtime's `maxLifetime` minus the task's
  agent and verifier timeouts and 300 s, so the trainer's role also needs
  `bedrock-agentcore:GetAgentRuntime` on the task Runtimes.
- The rollout gateway listens on `GATEWAY_HOST:GATEWAY_PORT`, and the harness calls it from
  inside the VPC. If every rollout scores 0 with no model calls, check that the security group
  rule and route below are in place.

**Check:** `train.log` shows `rollout N:` and `perf N:` lines for each step, and the run ends
with `Job '...' succeeded`.

## Step 6: summarize

```bash
bash examples/tmax_agent/train/slime/06_summarize.sh "$WORK_DIR"/runs/preopen_* "$WORK_DIR"/runs/baseline_*
```

For each run, this reads `train.log` and the harness's `tmax_rollout` records in CloudWatch
Logs, then writes `summary.json` and `harness_rollouts.json` into the run directory. It prints
a side-by-side table:

| Row | Meaning |
|---|---|
| `step_time_s`, `rollout_time_s`, `actor_train_s` | Mean ± sd over steps, from slime's `perf/*` metrics |
| `raw_reward`, `train_solved`, `test_solved` | Learning signal; solved means verifier reward > 0 |
| `claims`, `claim_hits`, `claim_wait_s` | Pre-open: rollouts that asked for a session, how many got one already started, and how long they waited |
| `harness_sandbox_start_s` | Time the harness's `SandboxClient.start()` took; near 0 for a pre-opened session |
| `preopen_idle_h` | Session-hours pre-opened sessions spent waiting to be claimed: the cost of pre-open |
| `sglang_context_errors` | Requests SGLang rejected as over-length; should be 0 now that the gateway enforces the engine's context length |
| `stop_reasons` | How the harness ended each training rollout |

## Step 7: clean up

```bash
bash examples/tmax_agent/train/slime/07_cleanup.sh             # task Runtimes only
bash examples/tmax_agent/train/slime/07_cleanup.sh --harness   # and the harness Runtime
```

The script asks for confirmation, then deletes the Runtimes recorded in the manifest. That
also ends any sessions they still hold. ECR images and S3 verifiers are kept, so you can
redeploy with step 3 without rebuilding.

## AWS setup

Replace `ACCOUNT`, `REGION`, `NAME` (the `name` in `config.toml`, used as the Runtime name
prefix), `REPO` (the ECR repository name) and `BUCKET` in the policies below.

### Execution roles (harness and task)

Both roles use this trust policy:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Service": "bedrock-agentcore.amazonaws.com"},
    "Action": "sts:AssumeRole",
    "Condition": {"StringEquals": {"aws:SourceAccount": "ACCOUNT"}}
  }]
}
```

**Task role.** The task role gets only what a Runtime needs to start: image pull, logs and
VPC network interfaces. It has no S3 or AgentCore permissions, because model-generated
commands run under it.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": "ecr:GetAuthorizationToken", "Resource": "*"},
    {"Effect": "Allow",
     "Action": ["ecr:BatchCheckLayerAvailability", "ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage"],
     "Resource": "arn:aws:ecr:REGION:ACCOUNT:repository/REPO"},
    {"Effect": "Allow",
     "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents",
                "logs:DescribeLogStreams", "logs:DescribeLogGroups"],
     "Resource": "arn:aws:logs:REGION:ACCOUNT:log-group:/aws/bedrock-agentcore/runtimes/*"},
    {"Effect": "Allow",
     "Action": ["ec2:CreateNetworkInterface", "ec2:DescribeNetworkInterfaces", "ec2:DeleteNetworkInterface",
                "ec2:CreateNetworkInterfacePermission", "ec2:AssignPrivateIpAddresses",
                "ec2:UnassignPrivateIpAddresses"],
     "Resource": "*"}
  ]
}
```

**Harness role.** The harness role gets the task role's statements plus permission to drive
task sessions, fetch verifiers, and emit traces:

```json
[
  {"Effect": "Allow",
   "Action": ["bedrock-agentcore:InvokeAgentRuntime", "bedrock-agentcore:StopRuntimeSession"],
   "Resource": ["arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/NAME_*",
                "arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/NAME_*/*"]},
  {"Effect": "Allow", "Action": "s3:GetObject", "Resource": "arn:aws:s3:::BUCKET/tmax/verifiers/*"},
  {"Effect": "Allow",
   "Action": ["xray:PutTraceSegments", "xray:PutTelemetryRecords", "xray:GetSamplingRules",
              "xray:GetSamplingTargets"],
   "Resource": "*"},
  {"Effect": "Allow", "Action": "cloudwatch:PutMetricData", "Resource": "*",
   "Condition": {"StringEquals": {"cloudwatch:namespace": "bedrock-agentcore"}}}
]
```

### Operator (steps 1–3, 6–7)

These permissions belong to the identity that builds, deploys, summarizes and cleans up:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "EcrPush", "Effect": "Allow",
     "Action": ["ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload", "ecr:UploadLayerPart",
                "ecr:CompleteLayerUpload", "ecr:PutImage", "ecr:BatchGetImage", "ecr:DescribeImages"],
     "Resource": "arn:aws:ecr:REGION:ACCOUNT:repository/REPO"},
    {"Sid": "EcrLogin", "Effect": "Allow", "Action": "ecr:GetAuthorizationToken", "Resource": "*"},
    {"Sid": "Verifiers", "Effect": "Allow", "Action": "s3:PutObject",
     "Resource": "arn:aws:s3:::BUCKET/tmax/verifiers/*"},
    {"Sid": "Runtimes", "Effect": "Allow",
     "Action": ["bedrock-agentcore:CreateAgentRuntime", "bedrock-agentcore:UpdateAgentRuntime",
                "bedrock-agentcore:GetAgentRuntime", "bedrock-agentcore:GetAgentRuntimeEndpoint",
                "bedrock-agentcore:ListAgentRuntimes", "bedrock-agentcore:DeleteAgentRuntime"],
     "Resource": "*"},
    {"Sid": "PassExecutionRoles", "Effect": "Allow", "Action": "iam:PassRole",
     "Resource": ["arn:aws:iam::ACCOUNT:role/HARNESS_ROLE", "arn:aws:iam::ACCOUNT:role/TASK_ROLE"],
     "Condition": {"StringEquals": {"iam:PassedToService": "bedrock-agentcore.amazonaws.com"}}},
    {"Sid": "VpcServiceLinkedRole", "Effect": "Allow", "Action": "iam:CreateServiceLinkedRole",
     "Resource": "arn:aws:iam::*:role/aws-service-role/network.bedrock-agentcore.amazonaws.com/AWSServiceRoleForBedrockAgentCoreNetwork",
     "Condition": {"StringLike": {"iam:AWSServiceName": "network.bedrock-agentcore.amazonaws.com"}}},
    {"Sid": "Summarize", "Effect": "Allow", "Action": "logs:FilterLogEvents",
     "Resource": "arn:aws:logs:REGION:ACCOUNT:log-group:/aws/bedrock-agentcore/runtimes/*"}
  ]
}
```

AgentCore creates the `AWSServiceRoleForBedrockAgentCoreNetwork` service-linked role the first
time a Runtime uses VPC mode. The `VpcServiceLinkedRole` statement is needed only if that role
does not exist yet.

### Trainer (step 5)

The training node invokes the harness for each rollout. With pre-open, it also starts and stops
task sessions itself, so it needs both actions on the harness and the task Runtimes:

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["bedrock-agentcore:InvokeAgentRuntime", "bedrock-agentcore:StopRuntimeSession"],
    "Resource": ["arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/NAME_*",
                 "arn:aws:bedrock-agentcore:REGION:ACCOUNT:runtime/NAME_*/*"]
  }]
}
```

### Network

- **Subnets.** The subnets need outbound access to ECR, S3, CloudWatch Logs, AgentCore and the
  package repositories that task images install from, through a NAT gateway or VPC
  endpoints. Runtimes created after AgentCore's May 2026 VPC change no longer get a
  service-managed S3 gateway, so the VPC itself must provide the S3 access for image pulls.
- **Training node security group.** Allow inbound TCP `GATEWAY_PORT` from the harness
  security group only. The harness calls the rollout gateway; nothing else should reach it.
- **Task security group.** No inbound rules: commands reach the sandbox through AgentCore,
  not over the network. Keep it separate from the cluster's internal-traffic group.
- **Docker networks on the training node.** A Docker bridge network whose CIDR overlaps the
  VPC, for example `172.31.0.0/16` in a default VPC, captures the replies to the harness
  subnets. The symptom is rollouts with zero model calls that time out. Remove the bridge,
  or add a host route for the harness subnets through the VPC gateway.
- **Quotas.** Each running rollout holds one harness session and one task session.
  Pre-open adds up to `MAX_PREOPENED` task sessions on top, which count against the
  account's active-session quota (5,000 in us-east-1 and us-west-2, 2,500 in other Regions).
