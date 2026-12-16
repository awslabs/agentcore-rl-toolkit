"""``TinkerSdkBackend`` — token sampling through the Tinker SDK.

Wraps a Tinker ``SamplingClient``: rendering is done by the gateway (Tinker cannot
render itself — use :class:`HfTemplateRenderer`), and this backend only samples token_ids
-> token_ids + logprobs.

Install the ``tinker_api`` or ``tinker_skyrl`` extra to use this backend.
"""

import logging
import pickle
from collections import OrderedDict
from typing import Any

import tinker

from ..trajectory import TurnRecord

logger = logging.getLogger(__name__)


class TinkerSdkBackend:
    """``SamplingBackend`` over an in-process Tinker ``SamplingClient``.

    Each gateway session samples through its own shadow copy of ``sampling_client``
    (the SDK's pickle round trip). A shadow copy shares the sampling session and
    weights but numbers its requests in a distinct block of ``seq_id`` values, so all
    of one rollout's turns carry one routing key: endpoints that forward
    ``<sampling_session_id>:<seq_id>`` (SkyRL's ``X-Session-ID``) let the sampler keep a
    rollout on one replica and reuse its prefix cache. Requests without a session use
    ``sampling_client`` itself.

    Args:
        sampling_client: a ``tinker`` ``SamplingClient`` (from
            ``service_client.create_sampling_client(...)``). Passed in so the caller
            controls model / weight-version lifecycle (create a fresh client after a
            weight update — stale clients silently sample old weights). Reassigning it
            also replaces every session's copy.
        max_session_clients: session copies retained, least recently used first out.
            An evicted session gets a new copy, and with it a new routing key.
    """

    def __init__(self, sampling_client: Any, max_session_clients: int = 4096) -> None:
        self.sampling_client = sampling_client
        self.max_session_clients = max_session_clients
        self._session_clients: OrderedDict[str, tuple[Any, Any]] = OrderedDict()

    def client_for(self, session_id: str | None) -> Any:
        """The sampling client for one gateway session's turns."""
        base = self.sampling_client
        if not session_id or session_id == "default" or self.max_session_clients < 1:
            return base
        cached = self._session_clients.get(session_id)
        if cached is not None and cached[0] is base:
            self._session_clients.move_to_end(session_id)
            return cached[1]
        # The SDK supports pickling to pass a SamplingClient to another process. Unpickling builds a
        # shadow client whose seq_ids start in a random block of 1e9 (an SDK internal, not an API).
        shadow = pickle.loads(pickle.dumps(base))
        self._session_clients[session_id] = (base, shadow)
        self._session_clients.move_to_end(session_id)
        while len(self._session_clients) > self.max_session_clients:
            self._session_clients.popitem(last=False)
        return shadow

    async def generate(
        self,
        *,
        prompt_ids: list[int],
        sampling_params: dict,
        session_id: str | None = None,
        image_data: Any = None,
        video_data: Any = None,
    ) -> TurnRecord:
        model_input = tinker.ModelInput.from_ints(list(prompt_ids))
        sp = tinker.SamplingParams(
            max_tokens=int(sampling_params.get("max_new_tokens", 4096)),
            temperature=sampling_params.get("temperature", 1.0),
            top_p=sampling_params.get("top_p", 1.0),
            stop=sampling_params.get("stop"),
        )
        client = self.client_for(session_id)
        result = await client.sample_async(prompt=model_input, num_samples=1, sampling_params=sp)
        seq = result.sequences[0]
        output_ids = list(seq.tokens)
        output_log_probs = list(seq.logprobs) if getattr(seq, "logprobs", None) is not None else []
        # tinker StopReason -> our coarse finish_reason; "length" must be preserved so
        # the trajectory metadata marks truncation.
        stop_reason = getattr(seq, "stop_reason", "stop")
        finish = "length" if str(stop_reason).lower() in ("length", "max_tokens") else "stop"

        return TurnRecord(
            prompt_ids=list(prompt_ids),
            output_ids=output_ids,
            finish_reason=finish,
            output_log_probs=output_log_probs,
        )


__all__ = ["TinkerSdkBackend"]
