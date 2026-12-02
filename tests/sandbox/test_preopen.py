"""Tests for SandboxPreopener with a fake SandboxClient (no AWS calls)."""

import asyncio
import threading
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from agentcore_rl_toolkit.sandbox import ClaimedSession, SandboxPreopener

ARN_A = "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/task_a"
ARN_B = "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/task_b"


class FakeClient:
    """Records starts and stops; a start can be made to block or fail."""

    def __init__(self, runtime_arn, log):
        self.runtime_arn = runtime_arn
        self.qualifier = "DEFAULT"
        self.log = log
        self.gates = {}  # session_id -> threading.Event a start waits on
        self.fail = set()  # session ids whose start raises
        self.block_all = None  # threading.Event every start waits on, if set
        self._client = MagicMock()
        self._client.stop_runtime_session.side_effect = self._stop

    def start(self, session_id):
        self.log.append(("start_begin", self.runtime_arn, session_id))
        gate = self.gates.get(session_id) or self.block_all
        if gate is not None:
            assert gate.wait(5), "test gate never opened"
        if session_id in self.fail:
            raise RuntimeError("start failed")
        self.log.append(("started", self.runtime_arn, session_id))

    def _stop(self, **kwargs):
        self.log.append(("stop", kwargs["agentRuntimeArn"], kwargs["runtimeSessionId"]))


@pytest.fixture
def env():
    log = []
    clients = {}

    def factory(arn):
        clients[arn] = FakeClient(arn, log)
        return clients[arn]

    return log, clients, factory


def started(log):
    return [entry[2] for entry in log if entry[0] == "started"]


def stopped(log):
    return [entry[2] for entry in log if entry[0] == "stop"]


async def settle():
    for _ in range(50):
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_claim_returns_a_preopened_session_once(env):
    log, _, factory = env
    pre = SandboxPreopener(max_preopened=4, client_factory=factory)
    pre.reserve(upcoming=[ARN_A, ARN_B])
    await settle()
    assert len(started(log)) == 2

    claim = await pre.claim(ARN_A)
    assert isinstance(claim, ClaimedSession)
    assert claim.preopened and claim.key == ARN_A
    assert claim.session_id in started(log)
    # Never handed out twice, and never handed to another key.
    pre.reserve(upcoming=[ARN_B])
    assert await pre.claim(ARN_A) is None
    other = await pre.claim(ARN_B)
    assert other.session_id != claim.session_id
    await pre.aclose()


@pytest.mark.asyncio
async def test_claim_without_preopen_is_a_miss(env):
    _, _, factory = env
    pre = SandboxPreopener(max_preopened=4, client_factory=factory)
    assert await pre.claim(ARN_A) is None
    assert pre.stats["claim_miss"] == 1
    await pre.aclose()


@pytest.mark.asyncio
async def test_window_is_capped_by_max_preopened(env):
    log, _, factory = env
    pre = SandboxPreopener(max_preopened=3, client_factory=factory)
    pre.reserve(upcoming=[ARN_A] * 10)
    await settle()
    assert len(started(log)) == 3
    assert pre.preopened_count() == 3
    await pre.aclose()


@pytest.mark.asyncio
async def test_drawn_rollouts_count_until_claimed(env):
    log, _, factory = env
    pre = SandboxPreopener(max_preopened=2, client_factory=factory)
    pre.reserve(drawn=[ARN_A], upcoming=[ARN_B])
    await settle()
    # The next draw replaces the window but the drawn rollout stays reserved.
    pre.reserve(upcoming=[])
    await settle()
    assert pre.preopened_count() == 1
    assert (await pre.claim(ARN_A)).preopened
    await pre.aclose()


@pytest.mark.asyncio
async def test_surplus_session_is_stopped_when_it_leaves_the_window(env):
    log, _, factory = env
    pre = SandboxPreopener(max_preopened=4, client_factory=factory)
    pre.reserve(upcoming=[ARN_A, ARN_B])
    await settle()
    b_session = next(e[2] for e in log if e[0] == "started" and e[1] == ARN_B)
    pre.reserve(upcoming=[ARN_A])
    await settle()
    assert stopped(log) == [b_session]
    assert pre.stats["surplus_stopped"] == 1
    await pre.aclose()


@pytest.mark.asyncio
async def test_started_session_is_preferred_over_an_older_pending_one(env):
    log, clients, factory = env
    gate = threading.Event()
    calls = []

    def first_blocks_factory(arn):
        client = factory(arn)
        original = client.start

        def start(session_id):
            calls.append(session_id)
            if len(calls) == 1:
                assert gate.wait(5)
            original(session_id)

        client.start = start
        return client

    pre = SandboxPreopener(max_preopened=2, client_factory=first_blocks_factory)
    pre.reserve(upcoming=[ARN_A, ARN_A])
    await settle()
    first, second = pre._ready[ARN_A]
    assert not first.task.done() and second.task.done()

    # Waiting on the older pending start would block until the gate opens.
    claim = await asyncio.wait_for(pre.claim(ARN_A), 1)
    assert claim.session_id == second.session_id and claim.preopened
    gate.set()
    await pre.aclose()


@pytest.mark.asyncio
async def test_failed_start_is_discarded_and_cleaned_up(env):
    log, clients, factory = env

    def failing_factory(arn):
        client = factory(arn)
        client.start = MagicMock(side_effect=RuntimeError("boom"))
        return client

    pre = SandboxPreopener(max_preopened=1, client_factory=failing_factory)
    pre.reserve(upcoming=[ARN_A])
    await settle()
    session_id = pre._ready[ARN_A][0].session_id
    assert await pre.claim(ARN_A) is None
    assert pre.stats["start_failed"] >= 1
    assert session_id in stopped(log)
    await pre.aclose()


@pytest.mark.asyncio
async def test_aclose_waits_for_an_in_flight_start_before_stopping(env):
    log, clients, factory = env
    gate = threading.Event()

    def gated_factory(arn):
        client = factory(arn)
        client.block_all = gate
        return client

    pre = SandboxPreopener(max_preopened=1, client_factory=gated_factory)
    pre.reserve(upcoming=[ARN_A])
    await asyncio.sleep(0.05)  # the start is now inside its thread
    close = asyncio.create_task(pre.aclose())
    await asyncio.sleep(0.05)
    assert not close.done(), "aclose must not stop a session whose start is still in flight"
    gate.set()
    await asyncio.wait_for(close, 2)
    kinds = [e[0] for e in log]
    assert kinds.index("started") < kinds.index("stop")


@pytest.mark.asyncio
async def test_start_waiting_on_limiter_is_cancelled_without_a_stop(env):
    log, _, factory = env

    class NeverLimiter:
        async def wait_async(self):
            await asyncio.Event().wait()

    pre = SandboxPreopener(max_preopened=1, client_factory=factory, start_limiter=NeverLimiter())
    pre.reserve(upcoming=[ARN_A])
    await settle()
    await asyncio.wait_for(pre.aclose(), 1)
    assert log == []


class StepLimiter:
    """Lets one start through per ``step()``."""

    def __init__(self):
        self._tokens = asyncio.Queue()

    async def wait_async(self):
        await self._tokens.get()

    async def step(self, n=1):
        for _ in range(n):
            self._tokens.put_nowait(None)
            await settle()


def start_order(log):
    return [entry[1] for entry in log if entry[0] == "start_begin"]


@pytest.mark.asyncio
async def test_starts_pass_the_limiter_in_window_order(env):
    log, _, factory = env
    limiter = StepLimiter()
    pre = SandboxPreopener(max_preopened=8, client_factory=factory, start_limiter=limiter)
    pre.reserve(drawn=[ARN_A], upcoming=[ARN_B, ARN_B, ARN_B, ARN_A])
    await limiter.step(5)
    assert start_order(log) == [ARN_A, ARN_B, ARN_B, ARN_B, ARN_A]
    await pre.aclose()


@pytest.mark.asyncio
async def test_demand_drawn_later_passes_queued_look_ahead_starts(env):
    log, _, factory = env
    limiter = StepLimiter()
    pre = SandboxPreopener(max_preopened=8, client_factory=factory, start_limiter=limiter)
    pre.reserve(upcoming=[ARN_A, ARN_A, ARN_A])
    pre.reserve(drawn=[ARN_B], upcoming=[ARN_A, ARN_A, ARN_A])
    await limiter.step(1)
    assert start_order(log) == [ARN_B]
    await pre.aclose()


@pytest.mark.asyncio
async def test_claimed_start_passes_the_limiter_first(env):
    log, _, factory = env
    limiter = StepLimiter()
    pre = SandboxPreopener(max_preopened=8, client_factory=factory, start_limiter=limiter)
    pre.reserve(upcoming=[ARN_A, ARN_A, ARN_B])
    await settle()
    claim = asyncio.create_task(pre.claim(ARN_B))
    await settle()
    await limiter.step(1)
    assert start_order(log) == [ARN_B]
    session = await asyncio.wait_for(claim, 1)
    assert session.key == ARN_B and not session.preopened
    await pre.aclose()


@pytest.mark.asyncio
async def test_release_only_calls_stop_runtime_session(env):
    log, clients, factory = env
    pre = SandboxPreopener(max_preopened=1, client_factory=factory)
    pre.reserve(upcoming=[ARN_A])
    claim = await pre.claim(ARN_A)
    await pre.release(ARN_A, claim.session_id)
    assert stopped(log) == [claim.session_id]
    # Stopping again (the harness already did) is quiet.
    clients[ARN_A]._client.stop_runtime_session.side_effect = ClientError(
        {"Error": {"Code": "ResourceNotFoundException", "Message": "gone"}}, "StopRuntimeSession"
    )
    await pre.release(ARN_A, claim.session_id)
    await pre.aclose()


@pytest.mark.asyncio
async def test_cancelled_claimer_stops_the_session(env):
    log, clients, factory = env
    gate = threading.Event()

    def gated_factory(arn):
        client = factory(arn)
        client.block_all = gate
        return client

    pre = SandboxPreopener(max_preopened=1, client_factory=gated_factory)
    pre.reserve(upcoming=[ARN_A])
    claim = asyncio.create_task(pre.claim(ARN_A))
    await asyncio.sleep(0.05)
    claim.cancel()
    with pytest.raises(asyncio.CancelledError):
        await claim
    gate.set()
    await settle()
    session_id = next(e[2] for e in log if e[0] == "start_begin")
    assert stopped(log) == [session_id]
    await pre.aclose()


@pytest.mark.asyncio
async def test_reserve_from_another_thread(env):
    log, _, factory = env
    pre = SandboxPreopener(max_preopened=2, client_factory=factory)
    assert await pre.claim(ARN_A) is None  # binds the loop
    thread = threading.Thread(target=pre.reserve, kwargs={"upcoming": [ARN_A, ARN_B]})
    thread.start()
    thread.join()
    await settle()
    assert len(started(log)) == 2
    await pre.aclose()


def test_reserve_before_binding_a_loop_raises(env):
    _, _, factory = env
    pre = SandboxPreopener(max_preopened=1, client_factory=factory)
    with pytest.raises(RuntimeError):
        pre.reserve(upcoming=[ARN_A])
