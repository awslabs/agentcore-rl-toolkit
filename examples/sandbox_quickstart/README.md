# Sandbox Quickstart

Run programs in an arbitrary Docker image deployed as a Bedrock AgentCore
Runtime sandbox. This example wraps a plain `debian:bookworm-slim` image with the
`agentcore-sandboxd` daemon and drives it with the sync sandbox client
(`agentcore_rl_toolkit.sandbox.SandboxClient`).

How it works: `agentcore-sandboxd` (a tiny Go binary, source in
[`sandboxd/`](../../sandboxd/)) satisfies AgentCore Runtime's container contract
(`/ping`, `/invocations` on port 8080 by default) and manages the
Healthy/HealthyBusy session state. Commands use RIP `start/get` over
`InvokeAgentRuntime`; the daemon owns execution and saves results independently
of the client connection.

Commands are argv lists: `sb.exec(["python", "script.py", "--name", "hello world"])`.
For shell syntax, use `sb.exec(["/bin/sh", "-c", "ls | head"])`.
The image must contain the requested executables; a shell is needed only when
explicitly invoked.

## 1. Build the binary

Run from `examples/sandbox_quickstart`:

```bash
../../sandboxd/build.sh --stage .
```

This cross-compiles a static ARM64 Linux binary. If Go is not installed, the
script uses a `golang` container. The sandbox image contains the daemon and
the workload's programs; `agentcore-rl-toolkit` runs client-side.

## 2. Deploy

Run from `examples/sandbox_quickstart` with the [AgentCore CLI](../../docs/site/src/content/docs/guides/installation.md#install-the-deployment-cli):

```bash
npm install -g @aws/agentcore

agentcore create --name sandboxquickstart --skip-git
cd sandboxquickstart
agentcore add runtime --name sandbox_quickstart --language python \
  --network-mode PUBLIC \
  --build-config '{"build":"Container","buildContextPath":"..","dockerfile":"Dockerfile"}'
agentcore deploy
agentcore status --json | jq -r '.resources[] | select(.resourceType == "runtime" and .name == "sandbox_quickstart") | .arn'
cd ..   # back to the example directory
```

The [Dockerfile](Dockerfile) copies the binary from step 1 and starts it; the
image installs no Python dependencies, and `--language python` only selects the
CLI's Runtime template. The project directory `sandboxquickstart/` is excluded from the image by the example's `.dockerignore`. See [Deploy an example](../../docs/site/src/content/docs/guides/installation.md#deploy-an-example) for what these commands create and [Remove a deployment](../../docs/site/src/content/docs/guides/installation.md#remove-a-deployment) for teardown.

Set `SANDBOX_RUNTIME_ARN` to the Runtime ARN that the `agentcore status --json` command above prints. After changing
`sandboxd`, rebuild the binary and rerun `agentcore deploy` from `sandboxquickstart/`.

The caller also needs IAM permissions for `bedrock-agentcore:InvokeAgentRuntime`,
`bedrock-agentcore:StopRuntimeSession` on the runtime.

### Use a different serving port

If a task needs port 8080, move sandboxd to another port so both servers can run
in the same session. For example, change the Dockerfile's final two lines to:

```dockerfile
EXPOSE 11000
CMD ["/opt/agentcore-sandbox/agentcore-sandboxd", "--listen", "0.0.0.0:11000"]
```

Build and push the image to ECR, then use boto3's `create_agent_runtime` or
`update_agent_runtime` with that image and the matching port configuration:

```python
protocolConfiguration={"serverProtocol": "HTTP", "port": 11000}
```

Requires boto3/botocore 1.43.123 or later.

Custom serving ports are supported for microVM runtimes in the range
8000–12000, excluding
[reserved platform ports](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-service-contract.html#runtime-reserved-ports).
See AWS's [serving port configuration](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-configure-invocation.html)
for the full contract.

## 3. Run the demo

```bash
uv sync
SANDBOX_RUNTIME_ARN=arn:aws:bedrock-agentcore:...:runtime/... uv run python run_sandbox.py
```

Expected output:

```text
Sandbox session: 1f0e7a2c-...
architecture: aarch64
exit_code=0 timed_out=False
stdout: hello from aarch64
/app
stderr:
stdout: hi from /tmp
Sandbox terminated.
```

Nonzero exits return results: `sb.exec(["/bin/sh", "-c", "exit 3"])` returns
`ExecResult(exit_code=3, ...)`. Execution timeouts raise `ExecTimeoutError`;
its `.result` retains partial output and the exit code, and `.handle` identifies
the execution.

```python
from agentcore_rl_toolkit.sandbox import ExecTimeoutError

with client.start() as sb:
    try:
        result = sb.exec(["/bin/sh", "-c", "printf before; sleep 5"], timeout=1)
    except ExecTimeoutError as error:
        print(error.result.stdout)  # before
```

## Background commands and recovery

```python
with client.start() as sb:
    handle = sb.exec(["/bin/sh", "-c", "sleep 2; printf done"], background=True)
    # Save sb.session_id and handle.invocation_id to transfer to another client.
    existing_handle = client.attach(sb.session_id).get_exec(handle.invocation_id)
    result = existing_handle.result(timeout=30)
    print(result.stdout)  # done
```

Exiting the context terminates the session, including unfinished commands. Use
explicit `start()`/`terminate()` when transferring ownership beyond this scope.
A local result-wait timeout raises `TimeoutError` and leaves the command running.
See the [SDK design](../../designs/sandbox_sdk.md) for recovery, error handling,
and storage/output limits.

## Local smoke test (no AWS needed)

Follow the [daemon's local smoke test](../../sandboxd/README.md#local-smoke-test)
to exercise session actions and command execution over plain HTTP.
