"""API server middleware (``--middleware``): model-name resolution, rollout routing and refresh orchestration."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import importlib
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable, MutableMapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Settings, is_model_name, load_settings
from .worker import WeightRefreshWorker

if TYPE_CHECKING:
    from vllm.engine.protocol import EngineClient
    from vllm.v1.engine.async_llm import AsyncLLM

SAMPLING_PATHS: tuple[str, ...] = ("/v1/completions", "/v1/chat/completions")
RPC_TIMEOUT_SECONDS: int = 180  # One collective call to every worker.
PREPARE_POLL_SECONDS: float = 2.0
PREPARE_TIMEOUT_SECONDS: int = 1800  # Download and merge on every node.
DRAIN_TIMEOUT_SECONDS: int = 1800  # In-flight responses to finish once admission is blocked; then they are aborted.
# ART's convention, not SkyRL's: ART's Tinker backend gives each rollout a shadow sampling client
# that numbers its requests in its own block of this many seq_ids (see replica_for).
SEQ_ID_BLOCK: int = 1_000_000_000


# --- Worker calls: every worker on every node ------------------------------------


def replica_count(engine: EngineClient | None) -> int:
    """Data-parallel replicas the API server dispatches to, on every node (1 without data parallelism)."""
    return len(getattr(getattr(engine, "engine_core", None), "core_engines", None) or [None])


async def all_workers(engine: AsyncLLM, method: str, *args: Any) -> list[dict[str, Any]]:
    # vLLM's public DP collective waits for all replicas but returns only the
    # first replica's result. Keep all acknowledgements for activation checks.
    core = engine.engine_core
    if hasattr(core, "core_engines"):
        groups = await asyncio.gather(
            *[
                core._call_utility_async("collective_rpc", method, RPC_TIMEOUT_SECONDS, args, {}, engine=replica)
                for replica in core.core_engines
            ]
        )
        return [worker for group in groups for worker in group]
    return await engine.collective_rpc(method, timeout=RPC_TIMEOUT_SECONDS, args=args)


def check_acknowledgements(
    results: list[dict[str, Any]], expected: int, version: str, step: str
) -> set[tuple[str, int]]:
    # Process IDs repeat across nodes; a worker is identified by host and PID.
    workers = {(r["host"], r["pid"]) for r in results}
    if len(results) != expected or len(workers) != expected:
        raise RuntimeError(f"Missing {step} acknowledgements")
    if any(r["version"] != version for r in results):
        raise RuntimeError(f"{step.capitalize()} version mismatch")
    return workers


async def prepare_on_nodes(
    engine: AsyncLLM,
    version: str,
    expected: int,
    *,
    poll: float = PREPARE_POLL_SECONDS,
    timeout: float = PREPARE_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Have every node download and merge ``version`` from S3; return once all workers report it ready.

    Each attempt has its own ID, so a retry after a failure prepares again rather than
    rereading the failed result. Raises ``LookupError`` when the checkpoint does not exist.
    When a worker reports that its model cannot apply the delta, every node prepares a full
    merge instead, still before requests are blocked.
    """
    attempt: str = uuid.uuid4().hex
    mode: str | None = None
    deadline = time.monotonic() + timeout
    while True:
        statuses = await all_workers(engine, "prepare_checkpoint", version, attempt, mode)
        check_acknowledgements(statuses, expected, version, "preparation")
        failed = [s for s in statuses if s["state"] == "failed"]
        if failed:
            hosts = sorted({s["host"] for s in failed})
            message = f"Preparation failed on {', '.join(hosts)}: {failed[0].get('error')}"
            raise (LookupError if any(s.get("not_found") for s in failed) else RuntimeError)(message)
        unsupported = [s for s in statuses if s["state"] == "delta_unsupported"]
        if unsupported:
            if mode == "full":
                raise RuntimeError(f"Full merge of {version} reported as a delta: {unsupported[0].get('error')}")
            print(json.dumps({"weight_refresh_full_merge": f"{version}: {unsupported[0].get('error')}"}), flush=True)
            attempt, mode = uuid.uuid4().hex, "full"
            continue
        if all(s["state"] == "ready" for s in statuses):
            return statuses
        if time.monotonic() > deadline:
            raise TimeoutError(f"Preparation of {version} did not finish within {timeout} s")
        await asyncio.sleep(poll)


# --- Requests: body, logprobs and rollout routing ----------------------------------


async def read_body(receive: Callable[[], Awaitable[Any]]) -> bytes:
    chunks: list[bytes] = []
    more = True
    while more:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise ConnectionError("Client disconnected")
        chunks.append(message.get("body", b""))
        more = message.get("more_body", False)
    return b"".join(chunks)


def replay(body: bytes, receive: Callable[[], Awaitable[Any]]) -> Callable[[], Awaitable[Any]]:
    """An ASGI ``receive`` that returns the already-read ``body`` once, then defers to ``receive``."""
    sent = False

    async def receive_body() -> MutableMapping[str, Any]:
        nonlocal sent
        if sent:
            return await receive()
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return receive_body


def replica_for(session_header: str, replicas: int) -> int | None:
    """Data-parallel rank for SkyRL's ``X-Session-ID`` (``<sampling_session_id>:<seq_id>``), or None.

    One rollout's turns come from one Tinker shadow sampling client, whose seq_ids share a
    block, so (session, block) is stable per rollout and a stable hash keeps the rollout
    on one replica and its prefix cache. Block 0 belongs to ordinary clients shared by
    many requests (evaluation, probes, and clients other than ART's); those keep vLLM's load-based routing.
    """
    if replicas < 2 or not session_header:
        return None
    session, _, seq = session_header.rpartition(":")
    if not session or not seq.isdigit() or int(seq) < SEQ_ID_BLOCK:
        return None
    key = f"{session}:{int(seq) // SEQ_ID_BLOCK}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % replicas


def route_headers(headers: list[tuple[bytes, bytes]], replicas: int) -> list[tuple[bytes, bytes]]:
    """Add ``X-data-parallel-rank`` for a rollout's requests unless the client chose a replica."""
    names = {name.lower() for name, _ in headers}
    if b"x-data-parallel-rank" in names:
        return headers
    session = next((value for name, value in headers if name.lower() == b"x-session-id"), b"")
    rank = replica_for(session.decode("latin-1"), replicas)
    return headers if rank is None else [*headers, (b"x-data-parallel-rank", str(rank).encode())]


def prepare_request(path: str, body: bytes, sampled_logprobs_only: bool = False) -> tuple[str | None, bytes]:
    """Return (model, body); raises ``ValueError`` for logprobs the serving profile cannot return.

    With ``sampled_logprobs_only`` (profiles whose sampler, like vLLM-Neuron's in-graph NKI sampling,
    accepts only ``logprobs: 0``), a completion request for one logprob per token is sent as 0, which
    returns each sampled token's logprob: SkyRL's external client sends ``logprobs: true`` and reads
    only that. Requests for more alternatives are rejected rather than silently answered without them.
    """
    try:
        payload = json.loads(body)
    except ValueError:
        return None, body
    if not isinstance(payload, dict):
        return None, body
    requested = payload.get("logprobs")
    if sampled_logprobs_only and path == "/v1/completions" and requested not in (None, False, 0):
        if requested is not True and requested != 1:
            raise ValueError("This serving profile returns only each sampled token's logprob (logprobs <= 1)")
        payload["logprobs"] = 0
        body = json.dumps(payload).encode()
    model = payload.get("model")
    return (model if isinstance(model, str) else None), body


# --- Refresh: version resolution and the activation of a new version ------------------


def is_refresh_worker(qualname: str | None) -> bool:
    """Whether ``--worker-extension-cls`` names ``WeightRefreshWorker`` or a platform's subclass of it."""
    module, _, name = str(qualname or "").rpartition(".")
    try:
        extension = getattr(importlib.import_module(module), name) if module else None
    except (ImportError, AttributeError):
        return False
    return isinstance(extension, type) and issubclass(extension, WeightRefreshWorker)


def check_serve_arguments(args: Any, tokens: list[str]) -> None:
    """Reject ``vllm serve`` arguments the refresh cannot run under."""
    if args.host not in ("127.0.0.1", "::1") and not tokens:
        raise ValueError("Weight refresh on a non-loopback --host requires --api-key or VLLM_API_KEY")
    if not is_refresh_worker(args.worker_extension_cls):
        raise ValueError("Weight refresh requires --worker-extension-cls naming a WeightRefreshWorker (sub)class")
    # vllm serve defaults to one API server per data-parallel rank; each would hold its own refresh state.
    if (getattr(args, "api_server_count", None) or 1) != 1:
        raise ValueError("Weight refresh requires vllm serve --api-server-count 1")


class RefreshController:
    """Activates ``<model_id>_<ckpt>`` the first time a sampling request names it.

    This mirrors vLLM's filesystem LoRA resolver for SkyRL's ``--external-inference-url``
    client: requests for a new version wait for its merge and refresh instead of failing,
    and versions that were replaced are rejected rather than reloaded.
    """

    def __init__(self, app: Any, settings: Settings) -> None:
        # vLLM stores its parsed CLI arguments on app.state; the middleware cannot see them earlier.
        args = getattr(app.state, "args", None)
        # The same API keys vLLM's own authentication accepts (--api-key, else VLLM_API_KEY).
        self.tokens: list[str] = [
            key for key in (getattr(args, "api_key", None) or [os.environ.get("VLLM_API_KEY")]) if key
        ]
        if args is not None:
            check_serve_arguments(args, self.tokens)
        self.app = app  # The vLLM FastAPI application.
        self.merged_dir: str = settings.merged_dir
        self.busy: bool = False  # Admission blocked while the weights are swapped.
        self.applying: bool = False  # Workers are copying into the resident weights.
        self.failed: bool = False  # The resident weights are unknown after a failed copy.
        self.task: tuple[str, asyncio.Task[dict[str, Any]]] | None = None  # (version, task) while a refresh runs
        self.active: int = 0  # Requests in flight, including streaming responses.
        self.retired: set[str] = set()  # Versions that were replaced; requests for them get 409.
        self.drained: asyncio.Event = asyncio.Event()
        self.drained.set()

    def authorized(self, scope: MutableMapping[str, Any]) -> bool:
        """vLLM checks API keys after this middleware, so a new model name must not start a refresh first."""
        if not self.tokens:
            return True
        header = dict(scope["headers"]).get(b"authorization", b"")
        return any(hmac.compare_digest(header, f"Bearer {token}".encode()) for token in self.tokens)

    def models(self) -> Any:
        # vLLM sets this in init_app_state, after build_app returns; read it per call.
        return self.app.state.openai_serving_models

    def served(self) -> str:
        return self.models().base_model_paths[0].name

    async def resolve(self, model: str | None) -> tuple[int, dict[str, Any]] | None:
        """Return None when the request may proceed, otherwise (status, body)."""
        while True:
            if self.failed:
                return 503, {"error": "Checkpoint refresh failed; restart required", "restart_required": True}
            if self.task is not None:
                version, task = self.task
                if model == self.served() and not self.busy:
                    return None  # The old version stays available while the new one is prepared.
                try:
                    await asyncio.shield(task)
                except Exception as exc:
                    if model == version:
                        status = 404 if isinstance(exc, LookupError) else 500
                        return status, {
                            "error": f"Activation of {version} failed: {exc}",
                            "restart_required": self.failed,
                        }
                continue
            if model is None or model == self.served():
                return None
            if model in self.retired:
                return 409, {"error": f"Model {model} was replaced by {self.served()}"}
            if not is_model_name(model):
                # Not a SkyRL <model_id>_<checkpoint_id>: answer without starting a refresh on any node.
                return 404, {"error": f"Model {model!r} is not a SkyRL <model_id>_<checkpoint_id> name"}
            self.task = (model, asyncio.create_task(self.refresh(model)))

    async def track(
        self,
        app: Callable[..., Awaitable[None]],
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[Any]],
        send: Callable[[Any], Awaitable[None]],
    ) -> None:
        # Counts request parsing and the entire streaming response,
        # not just requests already submitted to the engine.
        self.active += 1
        self.drained.clear()
        try:
            await app(scope, receive, send)
        finally:
            self.active -= 1
            if self.active == 0:
                self.drained.set()

    async def refresh(self, version: str) -> dict[str, Any]:
        """Prepare ``version`` on every node, swap it in on every worker, then release the old one."""
        try:
            started = time.monotonic()
            engine = self.app.state.engine_client
            # Every replica, including those on headless nodes: the API server's client manages
            # all data-parallel engines in vLLM's internal load-balancing mode.
            expected = engine.vllm_config.parallel_config.tensor_parallel_size * replica_count(engine)
            # Download and CPU merge run on each node and do not block requests to the old version.
            prepared_on = await prepare_on_nodes(engine, version, expected)
            prepared = time.monotonic()
            previous, staged, applied = await self.swap_weights(engine, version, expected)
            # Have each node delete its replaced merged checkpoint (never the base).
            try:
                await all_workers(engine, "release_checkpoint", previous)
            except Exception as exc:  # Serving already uses the new version; leftover files are harmless.
                print(json.dumps({"weight_refresh_cleanup_failed": f"{type(exc).__name__}: {exc}"}), flush=True)
        except BaseException:
            # Only a failed copy leaves the resident weights unknown; before it, the old version serves on.
            self.failed = self.applying
            raise
        finally:
            self.busy = self.applying = False
            self.task = None
        result: dict[str, Any] = {
            "version": version,
            "seconds": time.monotonic() - started,
            "prepare_seconds": prepared - started,
            "refresh_seconds": time.monotonic() - prepared,
            "nodes": sorted({s["host"] for s in prepared_on}),
            "staged": staged,
            "applied": applied,
        }
        print(json.dumps({"weight_refresh": result}), flush=True)
        return result

    async def swap_weights(
        self, engine: AsyncLLM, version: str, expected: int
    ) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
        """Block requests, copy ``version`` into every worker's resident weights, and advertise it.

        Returns the replaced version's name and the workers' staging and apply acknowledgements.
        Responses still in flight after ``DRAIN_TIMEOUT_SECONDS`` are aborted. A failure before the
        copy starts resumes the old version; a failure during it leaves the resident weights unknown
        (see ``refresh``).
        """
        from vllm.entrypoints.openai.models.protocol import BaseModelPath

        self.busy = True
        try:
            await asyncio.wait_for(self.drained.wait(), timeout=DRAIN_TIMEOUT_SECONDS)
            mode = "wait"
        except TimeoutError:
            print(json.dumps({"weight_refresh_aborted": self.active}), flush=True)
            mode = "abort"
        await engine.pause_generation(mode=mode, clear_cache=True)
        try:
            staged = await all_workers(engine, "stage_checkpoint", version)
            staged_workers = check_acknowledgements(staged, expected, version, "staging")
            self.applying = True
            applied = await all_workers(engine, "apply_checkpoint", version)
            if check_acknowledgements(applied, expected, version, "apply") != staged_workers:
                raise RuntimeError("Workers changed during refresh")
        except BaseException:
            if not self.applying:  # Staging reads to CPU only; the resident weights are unchanged.
                await engine.resume_generation()
            raise
        previous = self.served()
        # All request handlers share this list through the model registry. The path names
        # this node's copy; every node holds its own at its merged-checkpoints directory.
        checkpoint = str(Path(self.merged_dir) / version)
        self.models().base_model_paths[:] = [BaseModelPath(name=version, model_path=checkpoint)]
        self.retired.add(previous)
        await engine.resume_generation()
        return previous, staged, applied


class ModelResolver:
    """ASGI middleware, installed through vLLM's ``--middleware``: resolves sampling
    requests' model names and tracks in-flight requests."""

    def __init__(self, app: Callable[..., Awaitable[None]], settings: Settings | None = None) -> None:
        # vLLM's build_app constructs this, so invalid settings stop vllm serve from starting.
        self.app, self.settings = app, settings or load_settings()

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[Any]],
        send: Callable[[Any], Awaitable[None]],
    ) -> None:
        from fastapi.responses import JSONResponse

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = scope["app"].state  # Starlette passes the application in every scope.
        controller: RefreshController | None = getattr(state, "weight_refresh", None)
        if controller is None:
            controller = state.weight_refresh = RefreshController(scope["app"], self.settings)
        if scope["path"] not in SAMPLING_PATHS or scope["method"] != "POST":
            if controller.busy or controller.failed:
                response = JSONResponse({"error": "Checkpoint refresh in progress or failed"}, status_code=503)
                await response(scope, receive, send)
                return
            await controller.track(self.app, scope, receive, send)
            return
        if not controller.authorized(scope):
            await JSONResponse({"error": "Unauthorized"}, status_code=401)(scope, receive, send)
            return
        try:
            model, body = prepare_request(scope["path"], await read_body(receive), self.settings.sampled_logprobs_only)
        except ValueError:
            await JSONResponse({"error": "Invalid request"}, status_code=400)(scope, receive, send)
            return
        rejected = await controller.resolve(model)
        if rejected is not None:
            await JSONResponse(rejected[1], status_code=rejected[0])(scope, receive, send)
            return
        headers: list[tuple[bytes, bytes]] = [
            (k, str(len(body)).encode() if k.lower() == b"content-length" else v) for k, v in scope["headers"]
        ]
        # Keep each rollout on one replica; vLLM reads the rank from this header.
        replicas = replica_count(getattr(controller.app.state, "engine_client", None))
        scope = {**scope, "headers": route_headers(headers, replicas)}
        await controller.track(self.app, scope, replay(body, receive), send)
