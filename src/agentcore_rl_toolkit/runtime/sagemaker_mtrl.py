"""Serve SageMaker MTRL rollouts through an entrypoint written for the ``_config`` contract.

``@sagemaker_mtrl`` lets one ``AgentCoreRuntimeApp`` entrypoint serve every rollout caller:

* Payloads carrying ``_config`` (the slime, verl, and Tinker backends) reach the handler unchanged.
* SageMaker MTRL requests, ``{"prompt": <row JSON>, "metadata": {...}, "inferenceParams": {...}}``,
  reach it as ``{**row, "_config": {"base_url", "model_id", "api_key"}}``. ``base_url`` addresses the
  SDK's per-rollout loopback proxy, ``get_inference_proxy``, which adds SageMaker's bearer token and
  trajectory headers and applies ``inferenceParams``. The SDK's ``sagemaker_rft_handler`` reports the
  outcome and closes the proxy.

ART translates the request and checks the endpoint, which the SDK does not. ``_resolve_endpoint``
mirrors the SDK's endpoint fallback, which has no public API;
``tests/runtime/test_sagemaker_rft.py`` checks it against the installed SDK.
See ``designs/sagemaker_mtrl.md`` for the decisions. Requires the ``sagemaker_mtrl`` extra only when
a SageMaker request arrives.
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

#: SageMaker's RFT Runtime Service endpoints, ``https://job-runtime[.<stage>].sagemaker[-fips].<region>.api.aws``.
TRUSTED_ENDPOINT = r"https://job-runtime\.(?:[a-z0-9-]+\.)?sagemaker(?:-fips)?\.[a-z0-9-]+\.api\.aws"
# The inference headers SageMaker attributes a trajectory by; `make_inference_headers` builds them.
_TRAJECTORY_HEADERS = frozenset({"X-Amzn-SageMaker-Job-Arn", "X-Amzn-SageMaker-Trajectory-Id"})


def sagemaker_mtrl(
    handler: Callable | None = None,
    *,
    row: Callable[[dict], dict] | None = None,
    trusted_endpoint: str | None = None,
) -> Callable:
    """Let a ``_config`` entrypoint also serve SageMaker MTRL rollouts.

    Apply it beneath ``@app.entrypoint``. The handler keeps its signature, including a ``context``
    parameter. On SageMaker requests the SDK's ``sagemaker_rft_handler`` reports its result: a dict
    whose ``reward`` is a finite number, or a non-empty list of them for per-turn rewards, completes
    the trajectory. ``status: "error"``, any other reward, a non-dict result, or an exception fails
    it with reward 0.

    Args:
        handler: a synchronous or ``async`` function returning a dict.
        row: ``payload -> row`` for SageMaker requests; defaults to ``json.loads(payload["prompt"])``.
        trusted_endpoint: regular expression an endpoint taken or built from the request must fully
            match; defaults to ``TRUSTED_ENDPOINT``,
            ``https://job-runtime[.<stage>].sagemaker[-fips].<region>.api.aws``. An endpoint from
            ``RFT_RUNTIME_ENDPOINT``, set by the agent's operator, is not checked.
    """
    if handler is None:
        return functools.partial(sagemaker_mtrl, row=row, trusted_endpoint=trusted_endpoint)
    if inspect.isgeneratorfunction(handler) or inspect.isasyncgenfunction(handler):
        raise TypeError("sagemaker_mtrl requires a handler that returns a dict, not a generator")
    adapter = _MtrlAdapter(row=row or _prompt_row, trusted_endpoint=trusted_endpoint)

    # `functools.wraps` keeps the handler's signature visible, so bedrock-agentcore still passes
    # `context` when the handler declares it; the wrappers forward whatever arguments arrive.
    # `adapter.rollout` checks the endpoint before `sagemaker_rft_handler`, which reports to it, runs.
    if inspect.iscoroutinefunction(handler):

        @functools.wraps(handler)
        async def async_wrapper(payload: Any, *args: Any) -> Any:
            if not adapter.is_request(payload):
                return await handler(payload, *args)
            rollout = adapter.rollout(payload)

            async def run(_request: dict, *args: Any) -> Any:
                return _checked(await handler(rollout.task(), *args))

            return await _sagemaker_rft_handler(run)(rollout.request, *args)

        return async_wrapper

    @functools.wraps(handler)
    def wrapper(payload: Any, *args: Any) -> Any:
        if not adapter.is_request(payload):
            return handler(payload, *args)
        rollout = adapter.rollout(payload)

        def run(_request: dict, *args: Any) -> Any:
            return _checked(handler(rollout.task(), *args))

        return _sagemaker_rft_handler(run)(rollout.request, *args)

    return wrapper


def _sagemaker_rft_handler(run: Callable) -> Callable:
    from sagemaker.train.rft import sagemaker_rft_handler

    return sagemaker_rft_handler(run)


def _checked(result: Any) -> Any:
    # The SDK reports nothing for a non-dict result, so the trajectory would get no outcome.
    if not isinstance(result, dict):
        raise TypeError(f"entrypoint returned {type(result).__name__}, not a dict with a 'reward'")
    return result


def _prompt_row(payload: dict) -> dict:
    return json.loads(payload["prompt"])


@dataclass(frozen=True)
class _MtrlAdapter:
    """SageMaker MTRL's request shape and endpoint trust, for one decorated handler."""

    row: Callable[[dict], dict]
    trusted_endpoint: str | None

    def is_request(self, payload: Any) -> bool:
        # `_config` callers are excluded first, so a dataset row's own `metadata` cannot select this path.
        if not isinstance(payload, dict) or "_config" in payload:
            return False
        return isinstance(payload.get("prompt"), str) and isinstance(payload.get("metadata"), dict)

    def rollout(self, payload: dict) -> _MtrlRollout:
        """Accept one request; raises, before anything is reported, unless its endpoint is trusted.

        One endpoint serves both inference and feedback, and both carry a token signed with the
        Runtime's credentials, so an untrusted endpoint receives neither. ``_resolve_endpoint``
        resolves it as the SDK does. It must match ``trusted_endpoint`` unless it comes from
        ``RFT_RUNTIME_ENDPOINT``, which the agent's operator sets and a request cannot change. An
        endpoint built from the region is checked, since the request can name the region. The checked
        endpoint is set in the request's ``metadata``, which the SDK reads first, so its proxy and
        feedback client use exactly that; the SDK reads ``RFT_RUNTIME_ENDPOINT`` itself.
        """
        request = _with_arn_region(payload)
        endpoint, region = _resolve_endpoint(request["metadata"])
        metadata = {**request["metadata"], "region": region}
        if not metadata.get("endpoint") and os.environ.get("RFT_RUNTIME_ENDPOINT"):
            return _MtrlRollout(self, {**request, "metadata": metadata})
        pattern = self.trusted_endpoint or TRUSTED_ENDPOINT
        # TODO: drop this check once the SDK validates the endpoint itself (aws/sagemaker-python-sdk#6637).
        if not re.fullmatch(pattern, endpoint):
            raise ValueError(
                f"SageMaker MTRL endpoint {endpoint!r} does not match the trusted endpoint pattern {pattern!r}"
            )
        return _MtrlRollout(self, {**request, "metadata": {**metadata, "endpoint": endpoint}})


def _with_arn_region(payload: dict) -> dict:
    """``payload`` with ``metadata.region`` set from the job ARN when the request names no region.

    The documented request format has only ``jobArn`` and ``rolloutId`` in ``metadata``
    (https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-mtrl-agent.html),
    and without ``metadata.region`` the SDK takes the region from ``AWS_REGION``, else
    ``us-west-2``. An image may set ``AWS_REGION`` to a region other than the job's.
    """
    metadata = payload["metadata"]
    if _non_blank(metadata.get("region")):
        return payload
    region = _arn_region(metadata)
    return {**payload, "metadata": {**metadata, "region": region}} if region else payload


def _resolve_endpoint(metadata: Mapping[str, Any]) -> tuple[str, str]:
    """``(endpoint, region)`` of the RFT Runtime Service, as ``RolloutFeedbackClient`` resolves them.

    The endpoint is ``metadata["endpoint"]``, else ``RFT_RUNTIME_ENDPOINT``, else the one built from
    the region and ``RFT_STAGE``; the region is ``metadata["region"]``, else ``AWS_REGION``, else
    ``us-west-2``.
    """
    region = metadata.get("region") or os.environ.get("AWS_REGION") or "us-west-2"
    stage = os.environ.get("RFT_STAGE", "")
    prefix = f"job-runtime.{stage}." if stage and stage != "prod" else "job-runtime."
    endpoint = (
        metadata.get("endpoint")
        or os.environ.get("RFT_RUNTIME_ENDPOINT")
        or f"https://{prefix}sagemaker.{region}.api.aws"
    )
    return endpoint.rstrip("/"), region


def _non_blank(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _arn_region(metadata: Mapping[str, Any]) -> str | None:
    """The region field of the job ARN, ``arn:<partition>:sagemaker:<region>:<account>:...``."""
    arn = _non_blank(metadata.get("jobArn")) or _non_blank(metadata.get("job_arn"))
    parts = arn.split(":") if arn else []
    if len(parts) >= 6 and parts[0] == "arn" and parts[2] == "sagemaker":
        return _non_blank(parts[3])
    return None


@dataclass(frozen=True)
class _MtrlRollout:
    """One SageMaker MTRL rollout: the request ``sagemaker_rft_handler`` handles, and its ``_config`` payload."""

    adapter: _MtrlAdapter
    #: The request as ``sagemaker_rft_handler`` receives it, with its region and any checked endpoint.
    request: dict

    def task(self) -> dict:
        """The ``_config`` payload, served by the SDK's inference proxy.

        Call it inside ``sagemaker_rft_handler``, whose rollout context configures the proxy and
        closes it when the handler returns.
        """
        from sagemaker.train.rft import get_inference_proxy, make_inference_headers

        row = self.adapter.row(self.request)
        if not isinstance(row, dict):
            raise TypeError(f"SageMaker MTRL row must be a JSON object, got {type(row).__name__}")
        if "_config" in row:
            raise ValueError("SageMaker MTRL row must not contain reserved field '_config'")
        # The SDK's proxy sends whichever headers it can build, so an unattributed call would pass.
        if not _TRAJECTORY_HEADERS <= make_inference_headers(self.request["metadata"]).keys():
            raise ValueError("SageMaker MTRL metadata must name both the job and the trajectory")
        proxy = get_inference_proxy()
        return {
            **row,
            "_config": {"base_url": proxy.base_url, "model_id": proxy.model_id, "api_key": proxy.api_key},
        }
