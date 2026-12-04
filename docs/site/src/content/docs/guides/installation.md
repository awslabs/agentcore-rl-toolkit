---
title: Installation
description: Install the SDK dependencies for agent apps, rollout clients, and training, plus the AgentCore deployment CLI.
---

## Install the SDK

The core SDK supports Python 3.11+. Install it in the Python environment where
you run your agent or rollout client:

```bash
pip install 'agentcore-rl-toolkit[core]'
```

Or add it to a uv project:

```bash
uv add 'agentcore-rl-toolkit[core]'
```

The `core` extra includes agent apps and rollout clients. Install your agent
framework and its tools alongside the SDK; the
[examples](/agentcore-rl-toolkit/examples/) declare these dependencies in their
own `pyproject.toml` files.

For existing v0.1.x deployments, follow the [migration guide](https://github.com/awslabs/agentcore-rl-toolkit/blob/main/MIGRATION.md).

## Choose dependencies for your environment

For environments that need only part of the SDK, select the corresponding extra:

| What you run | Extra | Includes |
|---|---|---|
| Agent apps and rollout clients together | `core` | Both `server` and `rollout` |
| An agent app on AgentCore Runtime | `server` | `AgentCoreRuntimeApp` dependencies |
| Rollout or sandbox clients | `rollout` | HTTP rollout clients, rollout sessions, Sandbox SDK clients, and AWS helpers |
| A rollout gateway for token capture | `gateway` | Token rendering, protocol adapters, and trajectory capture dependencies |

For example, install the client dependencies in an evaluation environment:

```bash
pip install 'agentcore-rl-toolkit[rollout]'
```

The bare package has no external dependencies; extras install the dependencies
needed by each component.

For training, follow your
[backend's setup guide](/agentcore-rl-toolkit/guides/overview/#training-backends).
The `tinker_api`, `tinker_skyrl`, and `verl` extras include `rollout` and `gateway`.
Training environments can have additional Python and GPU requirements; Megatron
and the SkyRL service require Python 3.12.

## Install the deployment CLI

The example deployment recipes use the [AgentCore CLI](https://github.com/aws/agentcore-cli)
(`@aws/agentcore`, version 1.3 or later), installed separately from agent
dependencies. It needs Node.js 20.12 or later:

```bash
npm install -g @aws/agentcore
agentcore --version
```

The Python starter toolkit CLI (`bedrock-agentcore-starter-toolkit`) is no
longer supported, and the recipes no longer use it. Both CLIs install a command
named `agentcore`; make sure `agentcore --version` reports 1.3 or later.

### Deploy an example

The CLI deploys a project, so each example keeps a small project in a
subdirectory of the example. Its Runtime builds from the example directory
and its existing Dockerfile, so no example code moves. From the example
directory:

```bash
printf '\n<project>/\n' >> .dockerignore   # exclude the project from the build context
agentcore create --name <project> --skip-git
cd <project>
agentcore add runtime --name <runtime> --language python \
  --network-mode PUBLIC \
  --build-config '{"build":"Container","buildContextPath":"..","dockerfile":"Dockerfile"}'
agentcore deploy
agentcore status --json | jq -r '.resources[] | select(.resourceType == "runtime" and .name == "<runtime>") | .arn'
cd ..   # back to the example directory
```

- `buildContextPath` is relative to the project directory, so `..` is the
  example directory. `dockerfile` is relative to that build context, and the
  Dockerfile's `CMD` selects the app that starts.
- The first line adds the project directory to the example's `.dockerignore`.
  Do it before the first deploy: the project and its deployment state sit
  inside the build context, and examples that use `COPY . .` would otherwise
  bake them into the image on redeploy. The example READMEs use fixed project
  names that their `.dockerignore` files already exclude, so skip that line
  when you keep those names. Any other name needs the line.
- `add runtime` also writes an unused `app/<runtime>/` directory with notes for
  writing a new agent; the Runtime does not build from it.
- In an interactive terminal, `agentcore status` opens a status tree of
  resource names and deployment states. `agentcore status --json` prints
  `resources[]` entries with `resourceType`, `name`, `deploymentState`, and
  (once deployed) `arn`; the `jq` filter selects the named runtime's `arn`,
  which evaluation and training take as the agent ARN. Without `jq`, open the
  runtime's detail screen in the interactive tree.
- To redeploy after changing the example, run `agentcore deploy` again from the
  project directory.

The image builds on ARM64 CodeBuild. The CLI creates the ECR repository, the
CodeBuild project, and the Runtime execution role in a CloudFormation stack
named after the project, so use a different project name for each example you
deploy to the same account and Region. The first deploy to an account and
Region also creates the CDK bootstrap stack if it is missing.

For a private inference server or rollout gateway, deploy the Runtime into a
VPC that routes to it and allows traffic on its TCP port:

```bash
  --network-mode VPC \
  --network-config '{"vpcId":"vpc-xxxxxxxxxxxxxxxxx","subnets":["subnet-xxxxxxxxxxxxxxxxx"],"securityGroups":["sg-xxxxxxxxxxxxxxxxx"]}' \
```

In VPC mode, CodeBuild also runs in those subnets, so they need outbound
access to the base image, package indexes, and Amazon ECR, for example through
a NAT gateway.

Pass Runtime environment variables to `add runtime` as a JSON object:
`--environment-variables '{"NAME":"value"}'`.

### Remove a deployment

From the project directory, remove the Runtime from the project, then deploy
the change:

```bash
agentcore remove runtime --name <runtime>
agentcore deploy --yes
```

When the project has nothing left to deploy, `deploy --yes` deletes the
project's stack, including its ECR repository and execution role. CloudWatch
log groups and the CDK bootstrap stack remain. If you attached inline policies
to the execution role yourself, delete them first. CloudFormation does not
remove policies it did not create.

To try deploying the Math example, use the commands in its
[README](https://github.com/awslabs/agentcore-rl-toolkit/blob/main/examples/strands_math_agent/README.md#deploy-with-the-agentcore-cli).

## Install from source

From a checkout of this repository, install the SDK in editable mode:

```bash
pip install -e '.[core]'
```

Run this command from the repository root. Choose the extra for your environment,
such as `.[rollout]` for clients or `.[tinker_api]` for the Tinker integration.
