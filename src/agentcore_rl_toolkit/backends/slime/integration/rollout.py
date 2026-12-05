"""Per-sample rollout function for slime's ``--custom-generate-function-path`` hook.

    --custom-generate-function-path \
        agentcore_rl_toolkit.backends.slime.integration.rollout.generate
    --custom-reward-post-process-path \
        agentcore_rl_toolkit.backends.slime.integration.rewards.normalize_episode_rewards
    --custom-config-path /path/to/agentcore.yaml

    Config YAML keys:
        rollout_session_backend:     # passed to rollout_session.factory.make_session
          backend: agentcore_rl_toolkit.rollout_session.agentcore_http_session.AgentCoreHttpSession
          agentcore_runtime_arn: "arn:aws:bedrock-agentcore:..."
        gateway_port: 0              # 0 = auto-assign
        max_rollout_time: 1800
        tps_limit: 25                # new rollout sessions per second
        model_id: null               # defaults to args.hf_checkpoint
        chat_template_kwargs: null   # gateway renderer's apply_chat_template kwargs, e.g. {enable_thinking: false}
        sandbox_preopen:             # optional; see designs/sandbox_lookahead_preopen.md
          runtime_arn_path: task.runtime_arn   # payload path of the task sandbox Runtime ARN
          lookahead_batches: 1       # batches ahead announced by LookaheadDataSource
          max_preopened: 256         # cap on sessions started ahead of demand
          rollout_budget_s: null     # longest a rollout holds its sandbox; defaults to max_rollout_time
          rollout_budget_paths: []   # payload fields summed into a per-task budget, plus rollout_budget_s
          max_idle_s: null           # longest unclaimed wait; defaults to maxLifetime - rollout budget

Each rollout runs ``{**metadata.payload, "_config": {base_url, model_id, api_key}}``
in its own ``RolloutSession`` and reads a scalar ``reward`` from the returned dict.
With ``AgentCoreHttpSession``, the agent is an ``AgentCoreRuntimeApp``.

With slime's ``--use-score-centering`` (``--rollout-top-p 1``), the gateway captures the
sampler's top-``--score-centering-top-k`` head for every trained token, and each turn's
sampling params must pass slime's ``score_centering_request`` checks.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import logging
import uuid
from argparse import Namespace
from typing import Any

from pydantic import ValidationError
from slime.utils.http_utils import get_host_info
from slime.utils.misc import SingletonMeta
from slime.utils.processing_utils import load_tokenizer
from slime.utils.types import Sample

from agentcore_rl_toolkit.aws_tools.persistent_dict import NullPersister, PersistentDict
from agentcore_rl_toolkit.concurrency.rate_limiter import LocalRateLimiter
from agentcore_rl_toolkit.rollout_gateway import BaseTrace, HfTemplateRenderer, ThreadedGatewayServer, TraceRecord
from agentcore_rl_toolkit.rollout_gateway.gateway import RolloutGateway
from agentcore_rl_toolkit.rollout_gateway.sampling_backends.sglang_http import SglangHttpBackend
from agentcore_rl_toolkit.rollout_session.errors import RolloutContractError
from agentcore_rl_toolkit.rollout_session.factory import make_session, resolve_backend
from agentcore_rl_toolkit.sandbox.preopen import ClaimedSession, SandboxPreopener, max_idle_from_lifetime

logger = logging.getLogger(__name__)

_STATUS = {s.value: Sample.Status(s.value) for s in Sample.Status}

# SGLang's scheduler rejects inputs of ``context_len - 1 - 5`` tokens or more
# (``max_req_input_len`` in tp_worker.py, checked in managers/utils.py), so the usable
# budget is six tokens short of the context length.
_SGLANG_RESERVED_TOKENS = 6


def _gateway_context_budget(args: Namespace) -> int:
    """Token budget for the gateway's clamp; 0 (no clamp) when the context length is unknown."""
    context_length = getattr(args, "sglang_context_length", None) or 0
    return max(context_length - _SGLANG_RESERVED_TOKENS, 0) if context_length else 0


_REQUIRED = ("rollout_session_backend",)


@dataclasses.dataclass(frozen=True)
class AgentCoreRLConfig:
    rollout_session_backend: dict[str, Any] | None = None
    gateway_host: str | None = None
    model_id: str | None = None
    max_rollout_time: float = 1800.0
    tps_limit: int = 25
    gateway_port: int = 0
    history_mode: str = "linear"
    sandbox_preopen: dict[str, Any] | None = None
    chat_template_kwargs: dict[str, Any] | None = None

    @classmethod
    def from_args(cls, args: Namespace) -> AgentCoreRLConfig:
        config = cls(
            **{
                f.name: getattr(args, f.name)
                for f in dataclasses.fields(cls)
                if getattr(args, f.name, None) is not None
            }
        )
        missing = [name for name in _REQUIRED if getattr(config, name) is None]
        if missing:
            raise ValueError(
                f"Missing required config key(s): {missing}. Set them in the YAML passed to --custom-config-path."
            )
        return config


class AgentCoreRLService(metaclass=SingletonMeta):
    def __init__(self, args: Namespace) -> None:
        self.config = AgentCoreRLConfig.from_args(args)
        self.model_id = self.config.model_id or args.hf_checkpoint

        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        router_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        self.gateway = RolloutGateway(
            backend=SglangHttpBackend(router_url),
            renderer=HfTemplateRenderer(tokenizer, chat_template_kwargs=self.config.chat_template_kwargs),
            tokenizer=tokenizer,
            history_mode=self.config.history_mode,
        )
        self.server = ThreadedGatewayServer(
            self.gateway,
            host=self.config.gateway_host or get_host_info()[1],  # must be routable from ACR VPC
            port=self.config.gateway_port,
        )
        self.server.start()
        self.base_url = self.server.base_url

        # Fail at startup, not on every rollout, if the backend path does not resolve.
        resolve_backend(self.config.rollout_session_backend["backend"])
        self.session_rate_limiter = LocalRateLimiter(self.config.tps_limit)
        self.preopen = PreopenSettings.from_config(self.config.sandbox_preopen)
        self.preopener = (
            SandboxPreopener(
                max_preopened=self.preopen.max_preopened,
                start_limiter=self.session_rate_limiter,
                max_idle_s=self.preopen.idle_limit(self.config.max_rollout_time),
            )
            if self.preopen
            else None
        )
        logger.info("[agentcore] gateway=%s sglang=%s model_id=%s", self.base_url, router_url, self.model_id)


@dataclasses.dataclass(frozen=True)
class PreopenSettings:
    """The ``sandbox_preopen`` config block."""

    runtime_arn_path: tuple[str, ...]
    lookahead_batches: int = 1
    max_preopened: int = 256
    max_idle_s: float | None = None
    rollout_budget_s: float | None = None
    rollout_budget_paths: tuple[tuple[str, ...], ...] = ()
    # Per-key rollout budgets read from payloads (rollout_budget_paths); filled by key().
    _budgets: dict[str, float] = dataclasses.field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_config(cls, block: dict[str, Any] | None) -> PreopenSettings | None:
        if not block:
            return None
        unknown = set(block) - {
            "runtime_arn_path",
            "lookahead_batches",
            "max_preopened",
            "max_idle_s",
            "rollout_budget_s",
            "rollout_budget_paths",
        }
        if unknown:
            raise ValueError(f"Unknown sandbox_preopen key(s): {sorted(unknown)}")
        if "runtime_arn_path" not in block:
            raise ValueError("sandbox_preopen.runtime_arn_path is required")
        settings = cls(
            runtime_arn_path=tuple(str(block["runtime_arn_path"]).split(".")),
            lookahead_batches=int(block.get("lookahead_batches", 1)),
            max_preopened=int(block.get("max_preopened", 256)),
            max_idle_s=_optional_float(block.get("max_idle_s")),
            rollout_budget_s=_optional_float(block.get("rollout_budget_s")),
            rollout_budget_paths=tuple(tuple(str(p).split(".")) for p in block.get("rollout_budget_paths") or ()),
        )
        if settings.lookahead_batches < 0 or settings.max_preopened < 0:
            raise ValueError("sandbox_preopen.lookahead_batches and max_preopened must be nonnegative")
        return settings

    def idle_limit(self, max_rollout_time: float):
        """The pre-opener's ``max_idle_s``: ``max_idle_s`` if set, else maxLifetime minus the rollout budget.

        The rollout budget is ``rollout_budget_s`` plus, with ``rollout_budget_paths``, the sum of
        those payload values for the key's task. ``rollout_budget_s`` defaults to 0 with paths and to
        ``max_rollout_time`` without them; a key with paths but no recorded payload uses
        ``max_rollout_time``.
        """
        if self.max_idle_s is not None:
            return self.max_idle_s
        if not self.rollout_budget_paths:
            return max_idle_from_lifetime(
                self.rollout_budget_s if self.rollout_budget_s is not None else max_rollout_time
            )
        return max_idle_from_lifetime(lambda key: self._budgets.get(key, max_rollout_time))

    def key(self, payload: dict[str, Any] | None) -> str | None:
        """The task Runtime ARN at ``runtime_arn_path`` in ``payload``, or None.

        With ``rollout_budget_paths``, also records the payload's rollout budget for the key.
        """
        value = _lookup(payload, self.runtime_arn_path)
        if not (isinstance(value, str) and value):
            return None
        if self.rollout_budget_paths:
            parts = [_lookup(payload, path) for path in self.rollout_budget_paths]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in parts):
                budget = (self.rollout_budget_s or 0.0) + sum(parts)
                self._budgets[value] = max(budget, self._budgets.get(value, 0.0))
        return value


def _lookup(payload: Any, path: tuple[str, ...]) -> Any:
    value = payload
    for part in path:
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


async def generate(args: Namespace, sample: Sample, sampling_params: dict[str, Any]) -> list[Sample]:
    """Run one rollout on an ACR agent, returning one Sample per trajectory leaf."""
    service = AgentCoreRLService(args)
    # slime clears use_score_centering in the args it passes for evaluation.
    top_k = _score_centering_top_k(args)
    payload = _build_payload(sample)
    key = service.preopen.key(payload) if service.preopener else None
    claim = await service.preopener.claim(key) if key else None
    sid = claim.session_id if claim else str(uuid.uuid4())
    sample.session_id = sid
    if key:
        sample.metadata = {**(sample.metadata or {}), "preopen": _preopen_metadata(claim)}
        logger.info(
            "[agentcore] preopened=%d preopen_wait_s=%.3f preopen_idle_s=%.1f sid=%s",
            int(bool(claim and claim.preopened)),
            claim.wait_s if claim else 0.0,
            claim.idle_s if claim else 0.0,
            sid,
        )
    else:
        # One line per rollout ties the harness's records (keyed by this sid) to this run.
        logger.info("[agentcore] rollout sid=%s", sid)
    try:
        return await _generate(service, args, sample, sampling_params, payload, sid, top_k)
    finally:
        if key:
            # The harness stops its sandbox on its own exit path; this covers rollouts whose
            # harness invocation failed before reaching it. Stopping twice is a no-op.
            await service.preopener.release(key, sid)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _preopen_metadata(claim: ClaimedSession | None) -> dict[str, Any]:
    if claim is None:
        return {"preopened": False, "wait_s": 0.0, "idle_s": 0.0}
    return {"preopened": claim.preopened, "wait_s": claim.wait_s, "idle_s": claim.idle_s}


async def _generate(
    service: AgentCoreRLService,
    args: Namespace,
    sample: Sample,
    sampling_params: dict[str, Any],
    payload: dict[str, Any],
    sid: str,
    top_k: int,
) -> list[Sample]:
    # The session id doubles as the gateway's trajectory key, carried in the api-key slot.
    task = {**payload, "_config": {"base_url": service.base_url, "model_id": service.model_id, "api_key": sid}}

    service.gateway.create_session(
        sid,
        sampling_defaults=sampling_params,
        # The engine's usable context; the gateway clamps each turn to it, and answers
        # context_length_exceeded instead of forwarding a request SGLang would reject.
        max_context_tokens=_gateway_context_budget(args),
        num_top_logprobs=top_k,
        validate_sampling_params=_score_centering_validator(args) if top_k else None,
    )
    try:
        result, error = await _run_agent(service, sid, task)
        if error:
            logger.warning("[agentcore] rollout failed (sid=%s): %s", sid, error)

        records = await service.gateway.finish_session(sid, base_sample=BaseTrace(index=sample.index))
        records = [r for r in records if r.token_ids and r.response_length]
        if not records:
            return [_aborted(sample, error or "agent produced no LLM turns", args, top_k)]

        reward = _agent_reward(result) if error is None else 0.0
        return [_to_sample(sample, r, reward, args, top_k) for r in records]
    finally:
        await service.gateway.drop_session(sid)


async def _run_agent(service: AgentCoreRLService, sid: str, task: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Run the agent in its own rollout session; return (result, error).

    Leaving the session context shuts the session down, including on timeout.
    A bad backend config or malformed agent response raises, since it would recur
    on every rollout.
    """
    state = PersistentDict({"session_id": sid}, persister=NullPersister())
    session = make_session(sid, service.config.rollout_session_backend, state)
    try:
        async with session:
            await service.session_rate_limiter.wait_async()
            async with asyncio.timeout(service.config.max_rollout_time):
                await session.setup(task)
                dump = await session.run(task)
    except TimeoutError:
        return {}, f"rollout timed out after {service.config.max_rollout_time}s"
    except (RolloutContractError, ValidationError):
        raise
    except Exception as e:
        return {}, f"{type(e).__name__}: {e}"
    return dump.task_output or {}, dump.exception


def _build_payload(sample: Sample) -> dict[str, Any]:
    metadata = sample.metadata or {}
    payload = metadata.get("payload")
    if not isinstance(payload, dict):
        raise ValueError(
            'Dataset row has no `payload` field in its metadata. Author rows as {"metadata": {"payload": {...}}}.'
        )
    if "_config" in payload:
        raise ValueError("Dataset payload must not contain reserved field '_config'")
    return payload


def _agent_reward(result: dict[str, Any]) -> float | None:
    """Returns the agent's reward, or None to let slime's rm_hub score instead."""
    reward = result.get("reward")
    if reward is None:
        return None
    if isinstance(reward, bool) or not isinstance(reward, (int, float)):
        raise ValueError(f"Non-numeric reward from agent: reward={reward!r}")
    return float(reward)


def _score_centering_top_k(args: Namespace) -> int:
    """The sampler head width slime's score centering trains on, or 0 when it is off."""
    if not getattr(args, "use_score_centering", False):
        return 0
    if args.rollout_top_p < 1:
        raise ValueError("Exact top-p score centering is not supported through the gateway; use --rollout-top-p 1.")
    return args.score_centering_top_k


def _score_centering_validator(args: Namespace):
    from slime.utils.score_centering import score_centering_request

    return functools.partial(score_centering_request, args)


def _to_sample(
    base: Sample, record: TraceRecord, reward: float | None, args: Namespace | None = None, top_k: int = 0
) -> Sample:
    sample = Sample(
        index=base.index,
        group_index=base.group_index,
        rollout_id=base.index,
        prompt=base.prompt,
        label=base.label,
        session_id=base.session_id,
        tokens=list(record.token_ids),
        response=record.response,
        response_length=record.response_length,
        loss_mask=list(record.loss_mask),
        rollout_log_probs=list(record.logprobs),
        reward=reward,
        status=_STATUS[record.status.value],
        metadata={**(base.metadata or {}), "acr_session_id": base.session_id},
    )
    if top_k:
        _append_sampler_heads(sample, record, args, top_k)
    return sample


def _append_sampler_heads(sample: Sample, record: TraceRecord, args: Namespace, top_k: int) -> None:
    """Rebuild the response through slime's ``append_response_tokens``, one segment at a time.

    Trained segments carry their sampler head as ``score_centering_topk``; slime fills
    placeholder rows for the masked segments between them.
    """
    prompt_length = len(record.token_ids) - record.response_length
    response = record.token_ids[prompt_length:]
    sample.tokens = list(record.token_ids[:prompt_length])
    sample.response_length = 0
    sample.loss_mask = None
    sample.rollout_log_probs = None
    end = 0
    for offset, head in record.top_logprobs:
        if offset > end:
            sample.append_response_tokens(
                args, tokens=response[end:offset], trainable=False, update_terminal_info=False
            )
        end = offset + len(head)
        if head.ids.shape != (end - offset, top_k):
            raise RuntimeError(f"sampler head has shape {head.ids.shape}, expected {(end - offset, top_k)}")
        sample.append_response_tokens(
            args,
            tokens=response[offset:end],
            log_probs=record.logprobs[offset:end],
            meta_info={"score_centering_topk": (head.ids, head.logprobs)},
            update_terminal_info=False,
        )
    if end < len(response):
        sample.append_response_tokens(args, tokens=response[end:], trainable=False, update_terminal_info=False)
    if sample.loss_mask != list(record.loss_mask):
        raise RuntimeError("trained tokens without a sampler head")


def _aborted(base: Sample, reason: str, args: Namespace | None = None, top_k: int = 0) -> Sample:
    logger.warning("[agentcore] sample %s aborted: %s", base.index, reason)
    base.tokens = [0, 0]
    base.response = ""
    base.response_length = 1
    base.loss_mask = [0]
    base.rollout_log_probs = [0.0]
    base.reward = 0.0
    base.rollout_id = base.index
    base.remove_sample = True
    base.status = Sample.Status.ABORTED
    base.metadata = {**(base.metadata or {}), "abort_reason": reason}
    if top_k:
        # slime batches the sampler heads of every sample, so this one needs placeholders.
        base.tokens, base.response_length, base.loss_mask, base.rollout_log_probs = [0], 0, None, None
        base.rollout_topk_token_ids = base.rollout_topk_log_probs = None
        base.append_response_tokens(args, tokens=[0], trainable=False, update_terminal_info=False)
    return base
