# Look-ahead pre-open for sandbox sessions

| Field | Value |
| --- | --- |
| Status | Proposed |
| Implementation | Proposal |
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

With the look-ahead described here, two batches ahead, the median time a rollout
waited for its sandbox dropped from 2 s to 0 s. In the same runs, pre-opened
sessions spent most of their life waiting to be claimed: in one 382-episode run
about 95% of pre-opened session time was idle. The look-ahead depth trades rollout
latency against that idle time, so it is a configuration value rather than a fixed
policy.

The burst case matters most for GRPO: a step submits `batch_size ×
responses_per_prompt` rollouts at once, so every step starts with a burst of cold
starts unless they were issued earlier.

### Measured benefit

Start latency in us-east-2, measured with `SandboxClient.start()` against 60
Terminal-Bench 2.0 task Runtimes, each session stopped once started:

| Starts | p50 | p95 | Max |
| --- | --- | --- | --- |
| First start of each Runtime, 2 per second | 1.44 s | 1.73 s | 3.9 s |
| 64 to 512 at 10 or 12 per second | 1.38 to 1.40 s | 1.46 to 1.56 s | 2.8 s |
| 872 at 20 per second | 1.38 s | 2.22 s | 7.1 s |
| 872 at 25 per second, the account's session-creation quota | 1.47 s | 5.23 s | 17.7 s |
| 512 issued at once | 5.72 s | 23.4 s | 37.7 s |

Start latency did not depend on image size: a Runtime created from a 2 GB image
started its first session in 1.49 s. Image content is fetched when a session first
reads it, so the cost of a large image falls on the rollout's commands instead.
Reading the 2 GB took 324 s in each new session and 0.7 s on a second read.
Pre-open does not hide that cost, because it only starts the session.

So pre-open removes about 1.4 s from each rollout at moderate start rates, and up
to tens of seconds when a step starts sessions near the account's quota. Because
the starts move off the critical path, the trainer can also issue them earlier at
a lower rate. On TMax at 16 rollouts per step, with 11 to 14-minute steps, it did
not change step time measurably (see [Open questions](#open-questions)).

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
offset without advancing its state. It counts the run's remaining draws from the
start rollout, which slime reports through `load(start_rollout_id - 1)`: a run
resumed from a checkpoint, including a base checkpoint loaded as iteration 0,
starts after rollout 0. Groups slime returns to its buffer are
reported again when they are drawn again. The data source rejects over-sampling and
partial rollouts: a drawn group whose rollouts slime aborts before they start would
keep its reservation until the window moves past it.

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

A session whose start failed is skipped. If the claiming rollout is cancelled while
it waits for a start, the pre-opener stops that session once its start completes.

### Rate limits and quotas

Pre-opened sessions are ordinary sessions. They count against the account's
active-session quota and against the backend's start rate limit (`tps_limit` in the
slime backend), and the pre-opener shares that limiter rather than adding its own.
Operators size the session quota for `max_preopened` on top of the rollouts in
flight; a cap that leaves no room for the look-ahead disables it in practice.

Starts pass the limiter in priority order, not in the order they were created:
first starts a rollout has claimed and is waiting on, then outstanding demand, then
the look-ahead window in order. The next start is chosen when a limiter slot opens,
so a claim made while starts are queued moves its start to the front. Without this
ordering, the first `reserve()` of a run queues the current batch behind the whole
look-ahead window: with 16 rollouts, two batches ahead and 10 starts per second, the
slowest step-1 rollout waited 5.4 s instead of about 1.5 s.

The shared limiter still serializes a batch's sandbox starts, so a batch the window
did not cover waits longer than without pre-open, where each harness starts its own
sandbox outside the trainer's limiter and a batch's starts run in parallel. With 16
rollouts and 10 starts per second, the first batch's slowest wait was 2.9 s, against
1.8 s on demand. Steps the window covered waited at most 0.2 s.

### Session lifetime

A started sandboxd session reports `HealthyBusy` until it receives
`{"action": "stop"}`, so AgentCore does not reclaim a pre-opened session for being
idle while it waits. No heartbeat is needed.

The Runtime's `maxLifetime` counts from the session's start, not from its claim, so
time spent waiting unclaimed shortens the rollout's time in the session. A session
that reaches `maxLifetime` mid-rollout is terminated, and the next call under its ID
starts a new, empty session. Without a limit, the TMax depth-4 run claimed sessions
that had waited up to 3380 s against a 3600 s `maxLifetime`. Three of its rollouts
failed when their sessions expired.

The pre-opener therefore takes `max_idle_s`, the longest a session may exist before a
rollout claims it, measured from when its start is issued. A session that reaches the
limit unclaimed is stopped and replaced, and `claim()` never returns one, so a claimed
session has at least `maxLifetime - max_idle_s` left. In the slime backend,
`max_idle_s` defaults to each task Runtime's `maxLifetime` minus the rollout budget,
the longest a rollout holds its sandbox. The budget is `rollout_budget_s`, plus the
sum of the payload fields named in `rollout_budget_paths` when that is set, so tasks
with different timeouts get different budgets. On the TMax training subset, verifier
timeouts range from 600 s to 3600 s. One fixed budget large enough for the longest
verifier leaves 38 of 44 task Runtimes no idle time at all. Without
`rollout_budget_paths`, the budget defaults to `max_rollout_time`. The pre-opener
reads `maxLifetime` once per Runtime. A Runtime whose lifetime cannot be
read, or whose limit is zero or less, is not pre-opened, and its rollouts start
sessions on demand.

Ownership:

- Before it is claimed, the pre-opener owns a session and stops it if it leaves
  the window, if `aclose()` is called, or, best effort, at interpreter exit.
- After it is claimed, the rollout owns it. The harness terminates it as today.
  The backend also calls `release()` for the claimed ID when the rollout ends,
  because a failed or cancelled harness invocation never reaches the harness's
  cleanup. `release()` calls only `StopRuntimeSession`: sending `{"action": "stop"}`
  to a session the harness already stopped would start a new session to receive it.
  Stopping a stopped session is a no-op.

A start that is still waiting on the limiter is cancelled when its session leaves
the window. A start already issued to AgentCore cannot be cancelled; the pre-opener
waits for it to finish and then stops the session, because a stop that lands before
the start would leave a held session running until its maximum lifetime.

A session whose start fails is stopped and dropped from its key's queue. A rollout
that would have claimed it starts a session on demand.

### Concurrency model

The pre-opener is asyncio-based and bound to one event loop. `SandboxClient` is a
synchronous boto3 client, so starts and stops run through `asyncio.to_thread`.
One pre-opener serves one trainer process; backends that roll out from several
processes create one per process and split the look-ahead window between them.

### Permissions

The trainer starts and stops task sessions, so its role needs
`bedrock-agentcore:InvokeAgentRuntime` and `bedrock-agentcore:StopRuntimeSession` on
the task Runtimes, in addition to the harness Runtime. Deriving `max_idle_s` from
`maxLifetime` also needs `bedrock-agentcore:GetAgentRuntime` on the task Runtimes. The task sandbox's own role
and security group are unchanged.

### Observability

Each claim logs whether the session was pre-opened, how long the rollout waited for
it, and how long it had been waiting unclaimed. The first two measure the benefit;
the third measures the idle cost that `lookahead_batches` trades against.

## Public API

```python
from agentcore_rl_toolkit.sandbox import SandboxClient, SandboxPreopener, max_idle_from_lifetime

preopener = SandboxPreopener(
    max_preopened=256,
    client_factory=SandboxClient,   # runtime_arn -> SandboxClient
    start_limiter=limiter,          # shared with the backend's session-start limiter
    max_idle_s=max_idle_from_lifetime(rollout_budget_s=600),  # or a number
)

preopener.reserve(drawn=[...], upcoming=[...])     # from the data source

claimed = await preopener.claim(task_runtime_arn)  # ClaimedSession | None
session_id = claimed.session_id if claimed else str(uuid.uuid4())
try:
    ...  # run the rollout with session_id
finally:
    await preopener.release(task_runtime_arn, session_id)  # StopRuntimeSession; idempotent

await preopener.aclose()
```

Backend integration is opt-in. In the slime backend, a `sandbox_preopen` block in
the `--custom-config-path` YAML names the payload path of the task Runtime ARN and
sets `lookahead_batches`, `max_preopened` and, optionally, `rollout_budget_s` or
`max_idle_s`, and `--data-source-path` selects
`LookaheadDataSource`. Without the block, the backend generates session IDs as it
does today.

```yaml
sandbox_preopen:
  runtime_arn_path: task.runtime_arn
  lookahead_batches: 1
  max_preopened: 256
  rollout_budget_paths: [task.agent_timeout, task.verifier_timeout]
  rollout_budget_s: 300   # added to the per-task budget; max_idle_s = maxLifetime - budget
```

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
3. Validation on `examples/tmax_agent` with microVM task sandboxes, TMax training,
   and TBLite 2.0 evaluation: pre-open off and `lookahead_batches: 2` at the same
   batch shape, reporting sandbox wait, step time, idle pre-opened session time,
   reward curves, and that no session outlives the run. The harness logs
   `sandbox_start_s`, the time `SandboxClient.start()` takes, so both runs report
   the wait the same way.

## Out of scope

- **verl.** verl's dataloader owns prompt order. An integration needs either a
  sampler that exposes the next batches or a hook in `AgentCoreAgentLoop` that sees
  the batch before its rollouts start. `SandboxPreopener` itself is trainer-neutral.
- **Warming the session.** A pre-opened session could also read the task's large
  files before its claim, which would hide the lazy image fetch measured above. This
  needs a per-task way to name those files.
- **Harness sessions.** The harness session has its own cold start. Pre-opening it
  needs a way to start an `AgentCoreRuntimeApp` session without invoking the
  entrypoint and to keep it from being reclaimed while idle.

## Open questions

- **Default depth.** Pre-open stays opt-in through the `sandbox_preopen` block, and
  `lookahead_batches` defaults to 1 within it. One batch ahead hides any start that
  takes less than a step. Each extra batch adds a step of idle time per session. A
  10-step sweep on the Terminal-Bench 2.0 microVM subsets (16 rollouts per step,
  1.4 s median on-demand starts, 11 to 14-minute steps) measured:

  | `lookahead_batches` | Median wait | Max wait, steps 2+ | Idle share of pre-opened time |
  | --- | --- | --- | --- |
  | off | 1.43 s | 1.77 s | none |
  | 1 | 0.13 s | 0.20 s | 90% |
  | 2 | 0.12 s | 0.16 s | 94% |
  | 4 | 0.12 s | 0.20 s | 97% |

  Depths past one did not shorten the wait further. Median step time ranged from
  693 s to 840 s across the four runs with no trend by depth. Whether a deeper window
  pays off when starts approach the step time, for example GPU sandboxes, is not yet
  measured.
