"""Check the sampling contract sent to the real Tinker SDK types."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agentcore_rl_toolkit.rollout_gateway.sampling_backends.tinker_sdk import TinkerSdkBackend


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "expected_stop"),
    [({}, None), ({"stop": None}, None), ({"stop": []}, []), ({"stop": [151645]}, [151645])],
)
async def test_sampling_params_preserve_stop(params, expected_stop):
    client = SimpleNamespace(
        sample_async=AsyncMock(
            return_value=SimpleNamespace(sequences=[SimpleNamespace(tokens=[17], logprobs=[-0.2], stop_reason="stop")])
        )
    )
    await TinkerSdkBackend(client).generate(prompt_ids=[11, 12], sampling_params={"max_new_tokens": 2048, **params})
    wire = client.sample_async.call_args.kwargs["sampling_params"].model_dump(exclude_none=True)
    if expected_stop is None:
        assert "stop" not in wire
    else:
        assert wire["stop"] == expected_stop
    assert wire["max_tokens"] == 2048


class PicklableClient:
    """Stands in for a SamplingClient: copies made by pickling share the session, not identity."""

    copies = 0

    def __init__(self, session="sampler-1", shadow=False):
        self.session, self.shadow, self.calls = session, shadow, 0

    def __reduce__(self):
        return (PicklableClient._unpickle, (self.session,))

    @staticmethod
    def _unpickle(session):
        PicklableClient.copies += 1
        return PicklableClient(session, shadow=True)

    async def sample_async(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(sequences=[SimpleNamespace(tokens=[17], logprobs=[-0.2], stop_reason="stop")])


@pytest.mark.asyncio
async def test_each_session_samples_through_one_shadow_copy_of_the_current_client():
    base = PicklableClient()
    backend = TinkerSdkBackend(base)
    for _ in range(3):
        await backend.generate(prompt_ids=[1], sampling_params={}, session_id="rollout-a")
    await backend.generate(prompt_ids=[1], sampling_params={}, session_id="rollout-b")
    first, other = backend.client_for("rollout-a"), backend.client_for("rollout-b")
    # All of one rollout's turns share one copy (one routing key); rollouts get distinct copies.
    assert first.shadow and first.calls == 3 and other is not first and other.calls == 1
    assert first.session == other.session == base.session and base.calls == 0
    # Unsessioned requests use the client itself.
    for session in (None, "default"):
        await backend.generate(prompt_ids=[1], sampling_params={}, session_id=session)
    assert base.calls == 2


def test_weight_update_replaces_every_sessions_copy_and_old_sessions_are_evicted():
    backend = TinkerSdkBackend(PicklableClient(), max_session_clients=2)
    before = backend.client_for("rollout-a")
    backend.sampling_client = PicklableClient("sampler-2")  # Updated weights: a new sampling client.
    after = backend.client_for("rollout-a")
    assert after is not before and after.session == "sampler-2"
    backend.client_for("rollout-b")
    backend.client_for("rollout-c")
    assert list(backend._session_clients) == ["rollout-b", "rollout-c"]
    assert TinkerSdkBackend(PicklableClient(), max_session_clients=0).client_for("rollout-a").shadow is False
