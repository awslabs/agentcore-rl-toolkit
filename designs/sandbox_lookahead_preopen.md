# Look-ahead pre-open for sandbox sessions

| Field | Value |
| --- | --- |
| Status | Proposed |
| Implementation | Not started |
| Date | 2026-11-30 |

## Summary

A rollout that uses a separate task sandbox, such as
[`examples/tmax_agent`](../examples/tmax_agent/README.md), pays the sandbox's cold
start on its critical path: the harness calls `SandboxClient.start()` and waits for
AgentCore Runtime to allocate the session, pull the task image, and start sandboxd
before the agent's first command runs.

The trainer already knows which tasks come next. RL data sources draw prompts in a
deterministic order, so the rollouts of the next few batches, and therefore the
task Runtimes they need, are known before they are submitted. This design adds a
`SandboxPreopener` that uses that knowledge to start a fresh sandbox session for
each upcoming rollout ahead of time, then hands the session to exactly one rollout.

Pre-open changes when a session starts, not which session a rollout gets or how
long it lives. Every rollout still runs in its own new session, and that session is
stopped when the rollout ends.

## Motivation

Sandbox cold start grows with image size and with the number of sessions started at
once. Measurements from a slime deployment running Terminal-Bench tasks in the
Harbor format on AgentCore Runtime, one Runtime per task image. That deployment used
its own in-image command server rather than sandboxd; the session start path is the
same. The single-start figures were all served by capacity AgentCore had already
provisioned.

| Measurement | Median | p95 |
| --- | --- | --- |
| First start of a microVM session, one at a time (217 Runtimes) | 0.6 s | 1.2 s |
| microVM session start during a burst of 872 starts | 4.7 s | 16.3 s |
| Instance session on a GPU capacity provider (boot and environment setup) | 133 s | — |

With the look-ahead described here, two batches ahead for microVMs and five for the
GPU Instance sessions, the median time a rollout waited for its sandbox dropped from
2 s to 0 s on microVMs and from 135 s to 28 s on GPU Instances. In the same runs,
pre-opened microVM sessions spent most of their life waiting to be claimed: in one
382-episode run about 95% of pre-opened session time was idle. The look-ahead depth
trades rollout latency against that idle time, so it is a configuration value
rather than a fixed policy.

The burst case matters most for GRPO: a step submits `batch_size ×
responses_per_prompt` rollouts at once, so every step starts with a burst of cold
starts unless they were issued earlier.

### Relation to the OpenHands warm pool

The [OpenHands SWE-Gym example](../examples/openhands_swe_agent/README.md) runs task
setup before a rollout takes an inference concurrency slot, so setup overlaps
inference within the current batch. Look-ahead pre-open starts sessions for batches
that have not been submitted yet. The two compose: pre-open removes the session
start, and the warm pool hides the remaining in-session setup.

## Scope

In scope:

- Sandbox sessions started through `SandboxClient` against sandboxd images.
- Rollouts whose payload identifies the task Runtime before submission
  (`payload["task"]["runtime_arn"]` in `examples/tmax_agent`).
- A look-ahead hint from the training backend's data source, starting with slime.

Out of scope:

- Reusing a session for more than one rollout (see
  [Rejected alternatives](#rejected-alternatives)).
- Pre-opening harness sessions. See [Open questions](#open-questions).
- Substrates other than AgentCore Runtime.

## Design

### Session identity

The pre-opener chooses the session ID. A pre-opened session is started with
`SandboxClient.start(session_id)` under a fresh UUID, and the rollout that claims
it uses that UUID wherever the backend currently generates one: the gateway
session ID, the harness `runtimeSessionId`, and the `api_key` in `_config`.

`examples/tmax_agent` already starts its sandbox under the harness's own session ID
(`sandbox_client.start(context.session_id)`). sandboxd's `{"action": "start"}` only
sets the session hold, so a second start on a pre-opened session returns at once.
The harness needs no change: it finds its session already running.

Harnesses that generate their own sandbox session ID instead read the claimed ID
from the payload. The pre-opener does not dictate which.

### Keys and isolation

Sessions are grouped by key, the task Runtime ARN and qualifier. A session is
claimed only by a rollout with the same key. A rollout whose key has no ready
session starts one on demand, exactly as without pre-open. A session is never
handed to a rollout of another task, and a claimed session is never returned to
the pool.

### Look-ahead window

The data source reports each draw to the pre-opener:

```python
preopener.reserve(drawn=[key, ...], upcoming=[key, ...])
```

`drawn` lists the rollouts just submitted, one entry per response (a prompt with
`n` responses appears `n` times); they are appended to the outstanding demand.
`upcoming` lists the rollouts of the next `lookahead_batches` batches and replaces
the previous window. The pre-opener keeps one started session for each entry of
`demand + upcoming`, up to `max_preopened`:

- An entry gains a session start when it enters the window.
- When a key's count in the window falls below its started sessions, the newest
  surplus session (the one least likely to have finished starting) is stopped.
- Starting stops past the last step of the run, because the data source announces
  nothing beyond it.

For slime, a `LookaheadDataSource` subclass of slime's buffered data source
computes `upcoming` by replaying its own shuffle (`random.seed(seed + epoch)`) and
offset without advancing its state. Groups requeued after an abort come out of the
buffer unannounced and start their session on demand.

Without hints, the pre-opener does nothing and rollouts start sessions on demand.

### Claiming

`claim(key)` returns a session for one rollout:

1. A session of that key that has finished starting, if any.
2. Otherwise the oldest still-starting session of that key.
3. Otherwise `None`; the caller starts a session on demand.

Preferring a finished session over an older pending one is required for
correctness, not only latency. Under a session cap, waiting on a pending start
while a ready session of the same key sits unclaimed can deadlock: in a measured
run, every slot under the cap held an unclaimed pre-open while every worker waited
on a pending start that needed one more slot.

A claimed session's start is promoted ahead of look-ahead starts under the session
cap and the start rate limiter, so look-ahead work never delays a rollout that is
already running.

### Rate limits and quotas

Pre-opened sessions are ordinary sessions. They count against the account's
active-session quota and against the backend's start rate limit (`tps_limit` in the
slime backend), and the pre-opener shares that limiter rather than adding its own.
Operators size the session quota for `max_preopened` on top of the rollouts in
flight; a cap that leaves no room for the look-ahead disables it in practice.

### Session lifetime

A started sandboxd session reports `HealthyBusy` until it receives
`{"action": "stop"}`, so AgentCore does not reclaim a pre-opened session for being
idle while it waits. No heartbeat is needed. The Runtime's maximum session lifetime
still applies and bounds a leaked session.

Ownership:

- Before it is claimed, the pre-opener owns a session and stops it if it leaves
  the window, if `aclose()` is called, or, best effort, at interpreter exit.
- After it is claimed, the rollout owns it. The harness terminates it as today.
  The backend also calls `Sandbox.terminate()` for the claimed ID when the rollout
  ends, because a failed or cancelled harness invocation never reaches the
  harness's cleanup. Termination is idempotent.

A session whose start fails is dropped from its key's queue. A rollout that would
have claimed it starts a session on demand.

### Concurrency model

The pre-opener is asyncio-based and bound to one event loop. `SandboxClient` is a
synchronous boto3 client, so starts and stops run through `asyncio.to_thread`.
One pre-opener serves one trainer process; backends that roll out from several
processes create one per process and split the look-ahead window between them.

### Permissions

The trainer starts and stops task sessions, so its role needs
`bedrock-agentcore:InvokeAgentRuntime` and `bedrock-agentcore:StopRuntimeSession` on
the task Runtimes, in addition to the harness Runtime. The task sandbox's own role
and security group are unchanged.

### Observability

Each claim logs whether the session was pre-opened, how long the rollout waited for
it, and how long it had been waiting unclaimed. The first two measure the benefit;
the third measures the idle cost that `lookahead_batches` trades against.

## Public API

```python
from agentcore_rl_toolkit.sandbox import SandboxClient, SandboxPreopener

preopener = SandboxPreopener(
    client_factory=SandboxClient,   # runtime_arn -> SandboxClient
    max_preopened=256,
    start_limiter=limiter,          # shared with the backend's session-start limiter
)

preopener.reserve(drawn=[...], upcoming=[...])     # from the data source

claimed = await preopener.claim(task_runtime_arn)  # ClaimedSession | None
session_id = claimed.session_id if claimed else str(uuid.uuid4())
try:
    ...  # run the rollout with session_id
finally:
    await preopener.release(task_runtime_arn, session_id)  # terminate; idempotent

await preopener.aclose()
```

Backend integration is opt-in, through a backend configuration field that names the
payload path of the task Runtime ARN and sets `lookahead_batches`. When the field is
unset, the backend generates session IDs as it does today.

## Rejected alternatives

**Reusing sessions across rollouts.** Harbor tasks change the whole operating
system: packages, `/etc`, background services, and files outside the work
directory. Resetting a work directory leaks state between rollouts. The isolation
boundary AgentCore Runtime provides is the session, so each rollout gets a new one.

**A fixed number of warm sessions per key.** TMax-scale datasets have thousands of
task Runtimes, and a batch uses a small, changing subset of them. A fixed count per
key either starts sessions for every task or misses the ones the next batch needs.
The data source is the only component that knows which keys come next.

**Pre-opening inside the harness.** A harness session sees only its own task and
starts after the trainer invokes it, which is when the cold start is already on the
critical path.

**A heartbeat to keep sessions alive.** Needed for servers that report `Healthy`
while idle; sandboxd's session hold already keeps the session `HealthyBusy`.

## Implementation plan

1. `SandboxPreopener` in `src/agentcore_rl_toolkit/sandbox/`, with unit tests
   against a stubbed boto3 client: claim order, surplus stops, failed starts,
   priority of claimed starts under the cap, `aclose()` cleanup, and the deadlock
   case above.
2. slime integration: `LookaheadDataSource` and the session-ID handoff in
   `backends/slime/integration/rollout.py`, opt-in through `AgentCoreRLConfig`.
3. Validation on `examples/tmax_agent` with TMax training and TBLite 2.0 evaluation:
   `lookahead_batches` of 0 and 2 at the same batch shape, reporting sandbox wait,
   step time, idle pre-opened session time, and reward curves.
4. verl integration, subject to the open question below.

## Open questions

- **verl look-ahead.** verl's dataloader owns prompt order. The integration needs
  either a sampler that exposes the next batches or a hook in `AgentCoreAgentLoop`
  that sees the batch before its rollouts start.
- **Harness sessions.** The harness session has its own cold start. Pre-opening it
  needs a way to start an `AgentCoreRuntimeApp` session without invoking the
  entrypoint and to keep it from being reclaimed while idle.
- **Default depth.** Whether `lookahead_batches` should default to 0 (opt-in) or to a
  small value once validation shows the idle cost for typical TMax batch shapes.
