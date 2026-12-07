"""Look-ahead pre-open: start sandbox sessions for upcoming rollouts before they are submitted.

The training data source knows which rollouts come next. ``SandboxPreopener.reserve()`` receives
that knowledge as an ordered list of keys (task Runtime ARNs), and the pre-opener keeps one started
sandbox session per upcoming rollout. ``claim()`` hands a started session to exactly one rollout of
the same key; the rollout uses its session ID wherever it would otherwise generate one. Sessions
are never reused.

See ``designs/sandbox_lookahead_preopen.md`` for the decisions behind this module.
"""

from __future__ import annotations

import asyncio
import atexit
import collections
import concurrent.futures
import dataclasses
import logging
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterable
from typing import Any

from .client import SandboxClient

# AgentCore Runtime's maxLifetime when a Runtime's lifecycle configuration omits it.
DEFAULT_MAX_LIFETIME_S = 28800
# Threads for control-plane calls beyond one per pre-opened start, so stops never queue behind starts.
_SPARE_THREADS = 32
# Backoff after consecutive failed starts of a key: 1 s, doubling, capped.
_MAX_RETRY_DELAY_S = 60.0

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ClaimedSession:
    """A sandbox session handed to one rollout.

    Attributes:
        key: The key the session was started for (the task Runtime ARN).
        session_id: Runtime session ID; the rollout uses it as its session ID.
        preopened: Whether the session had been started before the claim.
        wait_s: Time ``claim()`` waited for the session to finish starting.
        idle_s: Time the started session waited unclaimed before the claim.
    """

    key: str
    session_id: str
    preopened: bool
    wait_s: float
    idle_s: float


@dataclasses.dataclass(eq=False)
class _Entry:
    key: str
    session_id: str
    task: asyncio.Task
    in_flight: bool = False  # the start call has been issued and cannot be cancelled
    issued_at: float | None = None  # monotonic time the start call was issued (the session's birth)
    started_at: float | None = None  # monotonic time the start finished
    deadline: float | None = None  # monotonic time after which no rollout may claim the session
    expiry: asyncio.TimerHandle | None = None
    rank: int = 0  # position in the window; lower ranks pass the start limiter first
    claimed: bool = False  # a rollout is waiting on this start; passes the limiter before any rank
    granted: asyncio.Future | None = None  # set when the entry may pass the start limiter


class SandboxPreopener:
    """Start sandbox sessions ahead of the rollouts that will use them.

    Bound to the event loop of its first ``reserve()`` or ``claim()`` call. ``reserve()`` may be
    called from that loop or, thread-safely, from any other thread once the loop is bound.

    Args:
        max_preopened: Upper bound on sessions started ahead of demand, across all keys.
        client_factory: Builds the ``SandboxClient`` for a key (a Runtime ARN). One client is
            built per key and reused.
        start_limiter: Optional object with ``async wait_async()``, awaited before each start.
            Share the backend's session-start limiter so pre-opens count against its rate.
            Starts pass it in priority order: starts a rollout is waiting on, then outstanding
            demand, then the look-ahead window in order.
        max_idle_s: Longest a session may exist before a rollout claims it, measured from
            when its start is issued. Set it to the task Runtime's maxLifetime minus the
            longest rollout, so a claimed session cannot reach its maximum lifetime mid-rollout.
            A number applies to every key. A callable is called once per key, in a worker
            thread, and returns the limit or ``None`` for no limit (see
            ``max_idle_from_lifetime``). A session that reaches the limit unclaimed is stopped
            and replaced; ``claim()`` never returns one. A key whose limit is zero or less is
            not pre-opened. ``None`` sets no limit.

    Starts and stops run on the pre-opener's own threads, not the event loop's default executor,
    so pre-opening does not delay other blocking calls of the trainer. After a key's start fails,
    the key is not started again for 1 s, doubling with each further failure up to 60 s.
    """

    def __init__(
        self,
        max_preopened: int,
        client_factory: Callable[[str], SandboxClient] = SandboxClient,
        start_limiter: Any | None = None,
        max_idle_s: float | Callable[[str], float | None] | None = None,
    ) -> None:
        if max_preopened < 0:
            raise ValueError("max_preopened must be nonnegative")
        self.max_preopened = max_preopened
        self._client_factory = client_factory
        self._start_limiter = start_limiter
        self._max_idle_s = max_idle_s
        self._idle_limits: dict[str, asyncio.Future] = {}  # key -> resolved idle limit
        self._disabled: set[str] = set()  # keys whose idle limit leaves no room to pre-open
        self._clients: dict[str, SandboxClient] = {}
        self._clients_lock = threading.Lock()
        self._demand: list[str] = []  # drawn, not yet claimed
        self._upcoming: list[str] = []
        self._ready: dict[str, collections.deque[_Entry]] = collections.defaultdict(collections.deque)
        self._background: set[asyncio.Task] = set()
        self._waiting: list[_Entry] = []  # starts not yet past the start limiter
        self._dispatcher: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_preopened + _SPARE_THREADS, thread_name_prefix="sandbox-preopen"
        )
        self._failures: collections.Counter[str] = collections.Counter()  # consecutive failed starts
        self._retry_at: dict[str, float] = {}  # key -> monotonic time its starts may resume
        self._retry_timer: asyncio.TimerHandle | None = None
        self._retry_when = 0.0
        self.stats = collections.Counter()
        _LIVE.add(self)

    # ---- public API -------------------------------------------------------------------------

    def reserve(self, drawn: Iterable[str] = (), upcoming: Iterable[str] = ()) -> None:
        """Report submitted rollouts and the predicted rollouts after them.

        ``drawn`` lists the rollouts just submitted, one key per rollout; they join the
        outstanding demand until claimed. ``upcoming`` replaces the previous look-ahead window.
        """
        drawn, upcoming = list(drawn), list(upcoming)
        loop = self._bind_loop_if_running()
        if loop is None:
            raise RuntimeError("reserve() called before the pre-opener is bound to an event loop")
        if _running_loop() is loop:
            self._apply_reserve(drawn, upcoming)
        else:
            loop.call_soon_threadsafe(self._apply_reserve, drawn, upcoming)

    async def claim(self, key: str) -> ClaimedSession | None:
        """Take a started session of ``key`` for one rollout, or ``None`` to start one on demand.

        A session that has finished starting is preferred over an older one still starting.
        A session whose start failed is discarded.
        """
        self._bind_loop()
        self._consume_demand(key)
        t0 = time.monotonic()
        try:
            while True:
                entry = self._take(key)
                if entry is None:
                    self.stats["claim_miss"] += 1
                    return None
                ready = entry.task.done()
                entry.claimed = True
                try:
                    await asyncio.shield(entry.task)
                except asyncio.CancelledError:
                    if not entry.task.cancelled():
                        # The claiming rollout was cancelled; the session is still ours to stop.
                        self._spawn(self._stop_entry(entry))
                        raise
                    continue
                except _PreopenDisabled:
                    continue
                except Exception:
                    self.stats["start_failed"] += 1
                    continue
                now = time.monotonic()
                if entry.deadline is not None and now >= entry.deadline:
                    # Its expiry timer has not run yet; the session is too old to hand out.
                    self.stats["expired"] += 1
                    self._spawn(self._stop_entry(entry))
                    continue
                self._cancel_expiry(entry)
                self.stats["claim_hit"] += 1
                return ClaimedSession(
                    key=key,
                    session_id=entry.session_id,
                    preopened=ready,
                    wait_s=now - t0,
                    idle_s=max(0.0, now - entry.started_at) if ready and entry.started_at else 0.0,
                )
        finally:
            self._refill()

    async def release(self, key: str, session_id: str) -> None:
        """Stop a claimed session when its rollout ends. Idempotent and never raises.

        Calls ``StopRuntimeSession`` only: invoking a stopped session would start a new one.
        """
        await self._run(self._stop_sync, key, session_id)

    async def aclose(self) -> None:
        """Stop every unclaimed session and cancel pending starts."""
        self._closed = True
        entries = [e for q in self._ready.values() for e in q]
        self._ready.clear()
        self._demand.clear()
        self._upcoming.clear()
        await asyncio.gather(*(self._stop_entry(e) for e in entries), return_exceptions=True)
        if self._dispatcher is not None:
            # It may be blocked in the limiter with nothing left to dispatch.
            self._dispatcher.cancel()
        if self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)
        if self._retry_timer is not None:
            self._retry_timer.cancel()
        self._executor.shutdown(wait=False)
        _LIVE.discard(self)

    def preopened_count(self) -> int:
        """Sessions started or starting and not yet claimed."""
        return sum(len(q) for q in self._ready.values())

    # ---- internals --------------------------------------------------------------------------

    def _bind_loop_if_running(self) -> asyncio.AbstractEventLoop | None:
        running = _running_loop()
        if running is not None and self._loop is None:
            self._loop = running
        return self._loop

    def _bind_loop(self) -> None:
        running = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = running
        elif self._loop is not running:
            raise RuntimeError("SandboxPreopener is bound to a different event loop")

    def _apply_reserve(self, drawn: list[str], upcoming: list[str]) -> None:
        if self._closed:
            return
        self._demand.extend(drawn)
        self._upcoming = upcoming
        self._refill()

    def _consume_demand(self, key: str) -> None:
        try:
            self._demand.remove(key)
        except ValueError:
            pass

    def _take(self, key: str) -> _Entry | None:
        queue = self._ready.get(key)
        if not queue:
            return None
        # A session that already started first: waiting on an older pending start while a
        # started one sits unclaimed can deadlock under a session cap.
        for entry in queue:
            if entry.task.done() and not entry.task.cancelled() and entry.task.exception() is None:
                queue.remove(entry)
                break
        else:
            entry = queue.popleft()
        if not queue:
            del self._ready[key]
        return entry

    def _refill(self) -> None:
        if self._closed or self._loop is None:
            return
        window = [k for k in self._demand + self._upcoming if k not in self._disabled][: self.max_preopened]
        need = collections.Counter(window)
        for key in set(need) | set(self._ready):
            queue = self._ready[key]
            for entry in [e for e in queue if e.task.done() and (e.task.cancelled() or e.task.exception())]:
                queue.remove(entry)
                if _disabled_start(entry):
                    continue
                self.stats["start_failed"] += 1
            while len(queue) > need[key]:
                # Newest first: it is the least likely to have finished starting.
                self.stats["surplus_stopped"] += 1
                self._spawn(self._stop_entry(queue.pop()))
            if not queue:
                del self._ready[key]
        # Walk the window in order, so the i-th session of a key takes the rank of that key's
        # i-th window position, and missing starts are created in window order.
        seen: collections.Counter[str] = collections.Counter()
        now = time.monotonic()
        for rank, key in enumerate(window):
            index = seen[key]
            seen[key] += 1
            queue = self._ready[key]
            if index < len(queue):
                queue[index].rank = rank
                continue
            retry_at = self._retry_at.get(key)
            if retry_at is not None and now < retry_at:
                self._schedule_retry(retry_at)
                if not queue:
                    del self._ready[key]
                continue
            entry = _Entry(key, str(uuid.uuid4()), task=None, rank=rank)  # type: ignore[arg-type]
            entry.task = self._loop.create_task(self._start(entry))
            queue.append(entry)
            self.stats["started"] += 1

    def _schedule_retry(self, when: float) -> None:
        if self._retry_timer is not None and self._retry_when <= when:
            return
        if self._retry_timer is not None:
            self._retry_timer.cancel()
        self._retry_when = when
        self._retry_timer = self._loop.call_later(max(0.0, when - time.monotonic()), self._retry_due)

    def _retry_due(self) -> None:
        self._retry_timer = None
        self._refill()

    def _record_start(self, key: str, ok: bool) -> None:
        if ok:
            self._failures.pop(key, None)
            self._retry_at.pop(key, None)
            return
        self._failures[key] += 1
        delay = min(_MAX_RETRY_DELAY_S, 2.0 ** (self._failures[key] - 1))
        self._retry_at[key] = time.monotonic() + delay

    async def _run(self, fn, *args):
        try:
            return await asyncio.get_running_loop().run_in_executor(self._executor, fn, *args)
        except RuntimeError:
            if not self._executor._shutdown:
                raise
            return await asyncio.to_thread(fn, *args)  # after aclose(): release() must still stop

    def _start_sync(self, key: str, session_id: str) -> None:
        self._client(key).start(session_id)

    async def _pass_limiter(self, entry: _Entry) -> None:
        if self._start_limiter is None:
            return
        entry.granted = self._loop.create_future()
        self._waiting.append(entry)
        if self._dispatcher is None or self._dispatcher.done():
            self._dispatcher = self._loop.create_task(self._dispatch())
            self._background.add(self._dispatcher)
            self._dispatcher.add_done_callback(self._background.discard)
        try:
            await entry.granted
        finally:
            if entry in self._waiting:
                self._waiting.remove(entry)

    async def _dispatch(self) -> None:
        # One limiter slot at a time goes to the highest-priority waiting start, chosen after
        # the slot opens so that a claim or a reserve during the wait is taken into account.
        while self._waiting:
            await self._start_limiter.wait_async()
            pending = [e for e in self._waiting if not e.granted.done()]
            if not pending:
                continue
            entry = min(pending, key=lambda e: (not e.claimed, e.rank))
            self._waiting.remove(entry)
            entry.granted.set_result(None)

    async def _start(self, entry: _Entry) -> None:
        limit = await self._idle_limit(entry.key)
        if limit is not None and limit <= 0:
            raise _PreopenDisabled(entry.key)
        await self._pass_limiter(entry)
        entry.in_flight = True
        entry.issued_at = time.monotonic()
        try:
            await self._run(self._start_sync, entry.key, entry.session_id)
        except Exception:
            logger.warning("Pre-open of %s failed", _short(entry.key), exc_info=True)
            self._record_start(entry.key, ok=False)
            # A failed start may still have created the session.
            await self._run(self._stop_sync, entry.key, entry.session_id)
            raise
        self._record_start(entry.key, ok=True)
        entry.started_at = time.monotonic()
        if limit is not None:
            entry.deadline = entry.issued_at + limit
            entry.expiry = self._loop.call_later(max(0.0, entry.deadline - entry.started_at), self._expire, entry)

    async def _idle_limit(self, key: str) -> float | None:
        future = self._idle_limits.get(key)
        if future is None:
            # One resolution per key, shared by concurrent starts; it outlives a cancelled start.
            future = self._idle_limits[key] = asyncio.ensure_future(self._resolve_idle_limit(key))
        return await asyncio.shield(future)

    async def _resolve_idle_limit(self, key: str) -> float | None:
        limit = self._max_idle_s
        if callable(limit):
            limit = await self._run(limit, key)
        if limit is not None and limit <= 0:
            logger.warning("Not pre-opening %s: its idle limit is %.0f s", _short(key), limit)
            self._disabled.add(key)
            self._loop.call_soon(self._refill)
        return limit

    def _expire(self, entry: _Entry) -> None:
        entry.expiry = None
        queue = self._ready.get(entry.key)
        if self._closed or not queue or entry not in queue:
            return  # claimed or already stopped
        queue.remove(entry)
        if not queue:
            del self._ready[entry.key]
        self.stats["expired"] += 1
        self._spawn(self._stop_entry(entry))
        self._refill()  # starts a replacement if the window still needs one

    @staticmethod
    def _cancel_expiry(entry: _Entry) -> None:
        if entry.expiry is not None:
            entry.expiry.cancel()
            entry.expiry = None

    async def _stop_entry(self, entry: _Entry) -> None:
        self._cancel_expiry(entry)
        # A start still waiting on the limiter is cancelled. One already issued runs to
        # completion first: stopping a session before its start lands would leave the
        # session running and held busy once the start completes.
        if not entry.task.done() and not entry.in_flight:
            entry.task.cancel()
        try:
            await asyncio.shield(entry.task)
        except BaseException:  # noqa: BLE001 - cancelled or failed starts are stopped below anyway
            pass
        if entry.in_flight:
            await self._run(self._stop_sync, entry.key, entry.session_id)

    def _stop_sync(self, key: str, session_id: str) -> None:
        client = self._client(key)
        try:
            client._client.stop_runtime_session(
                agentRuntimeArn=client.runtime_arn,
                runtimeSessionId=session_id,
                qualifier=client.qualifier,
                clientToken=str(uuid.uuid4()),
            )
            self.stats["stopped"] += 1
        except Exception as exc:  # noqa: BLE001 - already-stopped sessions are the common case
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code != "ResourceNotFoundException":
                logger.warning("StopRuntimeSession for %s... failed: %s", session_id[:8], exc)

    def _client(self, key: str) -> SandboxClient:
        with self._clients_lock:
            client = self._clients.get(key)
            if client is None:
                client = self._clients[key] = self._client_factory(key)
            return client

    def _spawn(self, coro) -> None:
        task = self._loop.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _stop_all_sync(self) -> None:
        # Runs at interpreter exit, possibly while the loop's thread still changes the queues.
        for _ in range(3):
            try:
                entries = [e for q in list(self._ready.values()) for e in list(q)]
                break
            except RuntimeError:  # a queue changed while it was copied
                continue
        else:
            return
        for entry in entries:
            try:
                self._stop_sync(entry.key, entry.session_id)
            except Exception:  # noqa: BLE001 - keep stopping the others
                logger.warning("Could not stop pre-opened session %s... at exit", entry.session_id[:8])


class _PreopenDisabled(Exception):
    """The key's idle limit leaves no time to pre-open its sessions."""


def _disabled_start(entry: _Entry) -> bool:
    return not entry.task.cancelled() and isinstance(entry.task.exception(), _PreopenDisabled)


def max_idle_from_lifetime(
    rollout_budget_s: float | Callable[[str], float], control_client_factory: Callable[[str], Any] | None = None
):
    """A ``max_idle_s`` callable: each task Runtime's maxLifetime minus ``rollout_budget_s``.

    Reads ``lifecycleConfiguration.maxLifetime`` with ``GetAgentRuntime`` (the Runtime's latest
    version). If the lookup fails, the key's limit is 0, so the key is not pre-opened.

    Args:
        rollout_budget_s: Longest time a rollout holds its sandbox session after claiming it, or
            a callable returning it for a key.
        control_client_factory: Builds a ``bedrock-agentcore-control`` client for a region. Called
            once per region; the default retries throttled lookups with adaptive backoff.
    """
    if control_client_factory is None:
        import boto3
        from botocore.config import Config

        session = boto3.session.Session()
        config = Config(retries={"mode": "adaptive", "max_attempts": 10})

        def control_client_factory(region: str):
            return session.client("bedrock-agentcore-control", region_name=region, config=config)

    clients: dict[str, Any] = {}
    clients_lock = threading.Lock()  # boto3 client creation is not thread-safe

    def control_client(region: str):
        with clients_lock:
            if region not in clients:
                clients[region] = control_client_factory(region)
            return clients[region]

    def limit(runtime_arn: str) -> float:
        try:
            region = runtime_arn.split(":")[3]
            runtime_id = runtime_arn.rsplit("/", 1)[-1]
            runtime = control_client(region).get_agent_runtime(agentRuntimeId=runtime_id)
            lifetime = (runtime.get("lifecycleConfiguration") or {}).get("maxLifetime", DEFAULT_MAX_LIFETIME_S)
        except Exception as exc:  # noqa: BLE001 - an unknown lifetime must not hand out expiring sessions
            logger.warning("Could not read maxLifetime of %s; not pre-opening it: %s", _short(runtime_arn), exc)
            return 0.0
        budget = rollout_budget_s(runtime_arn) if callable(rollout_budget_s) else rollout_budget_s
        return float(lifetime) - budget

    return limit


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _short(arn: str) -> str:
    return arn.rsplit("/", 1)[-1]


_LIVE: weakref.WeakSet[SandboxPreopener] = weakref.WeakSet()


@atexit.register
def _stop_unclaimed_at_exit() -> None:
    for preopener in list(_LIVE):
        preopener._stop_all_sync()
