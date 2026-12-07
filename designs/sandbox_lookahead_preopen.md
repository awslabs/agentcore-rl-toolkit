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
AgentCore Runtime to allocate the session's microVM and start sandboxd before the
agent's first command runs.

The trainer already knows which tasks come next. RL data sources draw prompts in a
deterministic order, so the rollouts of the next few batches, and therefore the
task Runtimes they need, are known before they are submitted. This design adds a
`SandboxPreopener` that uses that knowledge to start a fresh sandbox session for
each upcoming rollout ahead of time, then hands the session to exactly one rollout.

Pre-open changes when a session starts, not which session a rollout gets or how
long it lives. Every rollout still runs in its own new session, and that session is
stopped when the rollout ends.

## Motivation

A sandbox start is on the rollout's critical path, and a GRPO step submits
`batch_size × responses_per_prompt` rollouts at once, so every step begins with a
burst of starts. The backend's start limiter (`tps_limit` in slime) spreads that
burst out, which in turn delays the step's last rollouts by up to
`batch / tps_limit`. Starting the next batch's sessions during the current step
takes both costs off the critical path.

### Relation to the OpenHands warm pool

The [OpenHands SWE-Gym example](../examples/openhands_swe_agent/README.md) runs task
setup before a rollout takes an inference concurrency slot, so setup overlaps
inference within the current batch. Look-ahead pre-open starts sessions for batches
that have not been submitted yet. The two compose: pre-open removes the session
start, and the warm pool hides the remaining in-session setup.

## Measured effect

All measurements are in us-east-2 with sandboxd task images, one Runtime per task.

### Start latency

`SandboxClient.start()` against the 24 task Runtimes of `examples/tmax_agent` and
60 Terminal-Bench 2.0 task Runtimes, each session stopped once started:

| Starts | TMax p50 / p95 / max | Terminal-Bench 2.0 p50 / p95 / max |
| --- | --- | --- |
| First start of each Runtime, 2 per second | 1.47 / 1.60 / 2.8 s | 1.44 / 1.73 / 3.9 s |
| 64 to 512 at 10 or 12 per second | 1.38–1.41 / 1.51–1.63 / 3.9 s | 1.38–1.40 / 1.46–1.56 / 2.8 s |
| 872 at 20 per second | 1.38 / 1.50 / 2.5 s | 1.38 / 2.22 / 7.1 s |
| 872 at 25 per second, the account's session-creation quota | 1.38 / 1.55 / 2.6 s | 1.47 / 5.23 / 17.7 s |
| 512 issued at once | 6.87 / 30.7 / 45.1 s | 5.72 / 23.4 / 37.7 s |

Paced starts stayed near 1.4 s; issuing a step's starts at once raised the p95 to
23 to 31 s. A claimed pre-opened session is ready in about 0.12 s. Start latency did
not depend on image size (1.49 s for a 2 GB image), because image content is
fetched when a session first reads it. Reading the 2 GB took 324 s in each new
session, a cost pre-open does not hide (see [Out of scope](#out-of-scope)).

### Step time

A synthetic benchmark isolates the effect on step time. Each step draws a batch of
rollouts round-robin over the 24 TMax task Runtimes; a rollout claims a session or
starts one on demand, runs `sleep WORK` in it, and stops it, and steps are separated
by 30 s standing in for the actor update. With pre-open on, each step announces the
next (`lookahead_batches: 1`). `paced` passes every start through a 10-per-second
limiter, as the slime backend does; `burst` uses no limiter. The table reports the
steady-state step, which both claims pre-opened sessions and pre-opens the next
batch:

| Rollouts | Starts | Work | Step time, off | Step time, on |
| --- | --- | --- | --- | --- |
| 16 | paced | 10 s / 60 s | 13.3 s / 63.3 s | 10.6 s / 60.5 s |
| 16 | burst | 10 s / 60 s | 12.1 s / 62.2 s | 10.5 s / 60.9 s |
| 128 | paced | 10 s / 60 s | 24.6 s / 82.8 s | 11.2 s / 68.1 s |
| 128 | burst | 10 s / 60 s | 23.4 s / 77.1 s | 29.0 s / 78.3 s |
| 512 | paced | 10 s / 60 s | 63.1 s / 114.1 s | 31.7 s / 113.4 s |
| 512 | burst | 10 s / 60 s | 53.2 s / 111.7 s | 62.9 s / 134.6 s |

With paced starts, pre-open shortened steps of 128 or more rollouts by up to half.
At 16 rollouts it saved only the start itself. At 512 rollouts with 10 s of work,
the previous step was shorter than the window's 51 s of starts, so 400 of 512
claims found a ready session.

With burst starts, pre-open made larger steps slower although every claim found a
ready session: the current rollouts' `exec` and stop calls took longer while the
next batch's sessions were starting. The same slowdown erased the gain at 512
rollouts with 60 s of work and paced starts, where their p95 rose from 62 s to 89 s
(66 s in the final step, which pre-opens nothing). Two of 15,746 starts failed with
`ThrottlingException` after retries; their rollouts started on demand.

### Training runs

slime GRPO with Qwen3-4B at 16 rollouts per step. Starts are a small share of
these steps, so step time did not change, while idle pre-opened time grew with
depth. Terminal-Bench 2.0 microVM subsets, 10 steps of 11 to 14 minutes (median
step time 693 to 840 s, no trend by depth):

| `lookahead_batches` | Median wait | Max wait, steps 2+ | Idle share of pre-opened time |
| --- | --- | --- | --- |
| off | 1.43 s | 1.77 s | none |
| 1 | 0.13 s | 0.20 s | 90% |
| 2 | 0.12 s | 0.16 s | 94% |
| 4 | 0.12 s | 0.20 s | 97% |

TMax tasks, 9 steps of 7 to 8 minutes, with the per-task `max_idle_s` described
under [Session lifetime](#session-lifetime):

| `lookahead_batches` | Median start | Claim hits | Step time, mean ± sd | Idle pre-opened session-hours |
| --- | --- | --- | --- | --- |
| off | 1.42 s | none | 460 ± 128 s | 0 |
| 1 | 0.12 s | 128 of 152 | 500 ± 166 s | 17.9 |
| 2 | 0.12 s | 128 of 152 | 429 ± 64 s | 27.6 |
| 4 | 0.12 s | 128 of 152 | 479 ± 102 s | 55.6 |

The 24 misses per TMax run are the first step's 16 rollouts, which have no
look-ahead window, and the 8 evaluation rollouts, whose data source does not
pre-open.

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
reported again when they are drawn again. A drawn rollout stays in the demand until
it claims a session, so a group slime aborts before its rollouts start would hold
sessions for the rest of the run. The data source therefore rejects the options
under which slime aborts drawn groups: over-sampling, partial rollouts, and a
dynamic sampling filter.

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

A session whose start failed is skipped. After a failed start, the key is not
started again for 1 s, doubling with each consecutive failure up to 60 s, so a
throttled or misconfigured Runtime does not spend the shared limiter's slots on
retries; its rollouts start on demand meanwhile. If the claiming rollout is
cancelled while it waits for a start, the pre-opener stops that session once its
start completes.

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
starts a new, empty session. Without a limit, a depth-4 run on Terminal-Bench 2.0
tasks claimed sessions that had waited up to 3380 s against a 3600 s `maxLifetime`. Three of its rollouts
failed when their sessions expired.

The pre-opener therefore takes `max_idle_s`, the longest a session may exist before a
rollout claims it, measured from when its start is issued. A session that reaches the
limit unclaimed is stopped and replaced, and `claim()` never returns one, so a claimed
session has at least `maxLifetime - max_idle_s` left. In the slime backend,
`max_idle_s` defaults to each task Runtime's `maxLifetime` minus the rollout budget,
the longest a rollout holds its sandbox. The budget is `rollout_budget_s`, plus the
sum of the payload fields named in `rollout_budget_paths` when that is set, so tasks
with different timeouts get different budgets. On the Terminal-Bench 2.0 training
subset, verifier timeouts range from 600 s to 3600 s. One fixed budget large enough
for the longest verifier leaves 38 of 44 task Runtimes no idle time at all. Without
`rollout_budget_paths`, the budget defaults to `max_rollout_time`. A Runtime's
limit is resolved once, at its first start, so `LookaheadDataSource` reads the
budgets of the whole dataset before that: tasks that share a Runtime get the
longest budget among them. The pre-opener reads `maxLifetime` once per Runtime,
through one control-plane client per region that retries throttled lookups. A
Runtime whose lifetime cannot be read, or whose limit is zero or less, is not
pre-opened, and its rollouts start sessions on demand.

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
synchronous boto3 client, so starts, stops, and lifetime lookups run on the
pre-opener's own thread pool, one thread per pre-opened session plus spare threads
for stops. On the event loop's default executor, a window of slow starts would
hold every thread and delay the trainer's other blocking calls, including the
stops of finished rollouts.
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
  takes less than a step, and each extra batch adds a step of idle time per session
  (see [Training runs](#training-runs)). Whether a deeper window pays off when
  starts approach the step time, for example GPU sandboxes, is not yet measured.
- **Interference with in-flight rollouts.** In the [step benchmark](#step-time),
  rollouts' `exec` and stop calls slowed while the next batch's sessions were
  starting, most at 512 rollouts and with unpaced starts. Whether this comes from
  service-side start throughput or from the client is not yet measured. If it is
  service-side, the pre-opener could spread the window's starts over the expected
  step time instead of issuing them as fast as the limiter allows.
