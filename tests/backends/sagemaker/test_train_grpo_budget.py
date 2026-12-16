"""``train_grpo`` budget path against fakes: the pre-step check, the stop, the normal run. No AWS calls."""

import asyncio
import logging
from types import SimpleNamespace

import pytest

pytest.importorskip("sagemaker.train.training_session", reason="needs sagemaker-train>=1.27 (SageMaker extras)")

import agentcore_rl_toolkit.backends.sagemaker.train_grpo as tg  # noqa: E402
from agentcore_rl_toolkit.backends.sagemaker.budget import Prices  # noqa: E402
from agentcore_rl_toolkit.rollout_gateway import TraceRecord  # noqa: E402

PRICES = Prices(prefill=0.0, sample=1.0, train=0.0)  # $1 per 1M sample tokens keeps the arithmetic readable


def record() -> TraceRecord:
    return TraceRecord(token_ids=[1, 2, 10, 11], loss_mask=[1, 1], logprobs=[-0.5, -0.5])


class Done:
    def __init__(self, value=None):
        self.value = value

    def result(self, timeout=None):
        return self.value


class FakeTrainingClient:
    training_session_name = "fake-session"

    def __init__(self):
        self.calls: list[str] = []

    def get_tokenizer(self):
        return object()

    def create_sampling_client(self):
        return object()

    def forward_backward(self, datums, loss_fn):
        self.calls.append("forward_backward")
        return Done(SimpleNamespace(metrics={"loss": 0.1}))

    def optim_step(self, params):
        self.calls.append("optim_step")
        return Done()

    def save_state(self):
        self.calls.append("save_state")
        return Done(SimpleNamespace(model_package_arn="arn:ckpt"))

    def save_weights_and_get_sampling_client(self):
        self.calls.append("rebind")
        return object()

    def stop(self):
        self.calls.append("stop")


class FakeSageMaker:
    """Each describe reports ``per_step`` more sample tokens per completed optimizer step."""

    def __init__(self, tc: FakeTrainingClient, per_step: int):
        self.tc, self.per_step, self.names = tc, per_step, []

    def describe_training_session(self, TrainingSessionName):
        self.names.append(TrainingSessionName)
        sampled = self.per_step * self.tc.calls.count("optim_step")
        return {"TrainingSessionDetail": {"BillableTokenUsage": {"SampleTokenCount": sampled}}}


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.setattr(tg, "FINAL_READ_INTERVAL_S", 0)
    monkeypatch.setattr(tg, "FINAL_READ_MAX_WAIT_S", 0)
    tc = FakeTrainingClient()
    state = SimpleNamespace(tc=tc, sagemaker=FakeSageMaker(tc, per_step=300_000), prices_for=[], prompts=4)

    async def run_one_rollout(*, payload, **kwargs):
        reward = payload["reward"]
        payload["reward"] = 1.0 - reward  # alternate so every group has signal
        return [record()], reward, {}

    def get_prices(model, region):
        state.prices_for.append((model, region))
        return PRICES

    class FakeServer:
        def __init__(self, gw, host, port):
            self.base_url = "http://fake"

        def start(self):
            pass

        def shutdown(self):
            pass

    class FakeHttpClient:
        def __init__(self, *args, **kwargs):
            pass

        async def aclose(self):
            pass

    monkeypatch.setattr(tg, "get_prices", get_prices)
    monkeypatch.setattr(tg, "boto3", SimpleNamespace(client=lambda service, region_name: state.sagemaker))
    monkeypatch.setattr(tg, "ServiceClient", lambda **kw: SimpleNamespace(create_lora_training_client=lambda **kw: tc))
    monkeypatch.setattr(tg, "SageMakerSdkBackend", lambda sc: SimpleNamespace(set_sampling_client=lambda new: None))
    monkeypatch.setattr(tg, "RolloutGateway", lambda **kw: object())
    monkeypatch.setattr(tg, "HfTemplateRenderer", lambda *a, **kw: object())
    monkeypatch.setattr(tg, "ThreadedGatewayServer", FakeServer)
    monkeypatch.setattr(tg, "AgentCoreHttpClient", FakeHttpClient)
    monkeypatch.setattr(tg, "LocalRateLimiter", lambda *a: object())
    monkeypatch.setattr(tg, "local_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(tg, "run_one_rollout", run_one_rollout)
    monkeypatch.setattr(tg, "load_dataset", lambda path: [{"reward": 0.0} for _ in range(state.prompts)])
    return state


def run(**overrides) -> None:
    base = {"dataset_path": "train.jsonl", "batch_size": 1, "responses_per_prompt": 2, "base_model_arn": "m"}
    asyncio.run(tg.train(tg.Config(**{**base, **overrides})))


def test_no_budget_means_no_pricing_and_no_describe(harness):
    run()
    assert harness.prices_for == []
    assert harness.sagemaker.names == []
    assert harness.tc.calls.count("optim_step") == 4
    assert harness.tc.calls[-2:] == ["save_state", "stop"]


def test_budget_stops_after_checkpoint_and_exits_cleanly(harness, caplog):
    # $0.30 per step: the check before step 1 sees 86% (warn), the one before step 2 sees $0.60 >= $0.35
    with caplog.at_level(logging.INFO):
        run(max_budget_usd=0.35, region="us-west-2")
    tc = harness.tc
    assert harness.prices_for == [("m", "us-west-2")]
    assert tc.calls.count("optim_step") == 2
    assert tc.calls[-2:] == ["save_state", "stop"]
    assert harness.sagemaker.names == ["fake-session"] * 5  # 3 pre-step checks + 2 final reads (settled)
    messages = [r.getMessage() for r in caplog.records]
    assert "step 1 | spent $0.3000 | projected $1.2000 for 4 steps | budget $0.3500 | 80% of budget used" in messages
    assert any(m.startswith("step 2 | spent $0.6000") and m.endswith("budget exhausted") for m in messages)
    assert "Stopping: spent $0.6000 of the $0.3500 budget after 2 steps; resume from arn:ckpt" in messages
    assert "Waiting up to 0 s for the last usage to be counted" in messages
    assert "Final spend: $0.6000 at list price" in messages
    assert not any("Training complete" in m for m in messages)


def test_budget_not_reached_runs_to_completion(harness, caplog):
    with caplog.at_level(logging.INFO):
        run(max_budget_usd=5.0)
    assert harness.tc.calls.count("optim_step") == 4
    assert harness.tc.calls[-2:] == ["save_state", "stop"]
    assert harness.tc.calls.count("save_state") == 1
    assert any("Training complete" in r.getMessage() for r in caplog.records)


def test_final_spend_says_when_usage_is_still_being_counted(harness, caplog):
    # Usage keeps growing after the stop, so the reads never settle within the wait.
    sagemaker = harness.sagemaker
    original = sagemaker.describe_training_session

    def growing(TrainingSessionName):
        response = original(TrainingSessionName)
        if "stop" in harness.tc.calls:
            usage = response["TrainingSessionDetail"]["BillableTokenUsage"]
            usage["SampleTokenCount"] += 10_000 * len(sagemaker.names)
        return response

    sagemaker.describe_training_session = growing
    with caplog.at_level(logging.INFO):
        run(max_budget_usd=0.35, region="us-west-2")
    messages = [r.getMessage() for r in caplog.records]
    assert not any(m.startswith("Final spend:") for m in messages)
    assert any(
        m.startswith("Spend so far: $0.6")
        and m.endswith("usage was still being counted after 0 s, so the bill can be higher")
        for m in messages
    )
