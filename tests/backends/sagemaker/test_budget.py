"""``budget`` tests: pricing lookups, spend, and the stop/warn decision. No AWS calls."""

import json
import logging

import pytest

from agentcore_rl_toolkit.backends.sagemaker import budget as b

ARN = "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/openai-reasoning-gpt-oss-20b/3.43.2"
PRICES = b.Prices(prefill=0.12, sample=0.30, train=0.36)


def describe(prefill=0, sample=0, train=0) -> dict:
    return {
        "TrainingSessionDetail": {
            "TrainingSessionName": "s",
            "BillableTokenUsage": {
                "PrefillTokenCount": prefill,
                "SampleTokenCount": sample,
                "TrainingTokenCount": train,
            },
        }
    }


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (ARN, "openai-reasoning-gpt-oss-20b"),
        ("arn:aws:sagemaker:us-east-1:aws:hub-content/SageMakerPublicHub/Model/qwen-7b", "qwen-7b"),
        ("qwen-7b", "qwen-7b"),
    ],
)
def test_model_id_from_arn(model, expected):
    assert b.model_id_from_arn(model) == expected


@pytest.mark.parametrize("model", ["", "arn:aws:sagemaker:us-west-2:aws:hub-content/SageMakerPublicHub/Model/"])
def test_model_id_from_arn_rejects(model):
    with pytest.raises(ValueError):
        b.model_id_from_arn(model)


def test_usage_type_region_prefix():
    assert b.usage_type("us-west-2", "Sample", "m") == "USW2-MultiTurnRFT:Session-LORA-Sample-m"
    assert b.usage_type("us-east-1", "Train", "m") == "USE1-MultiTurnRFT:Session-LORA-Train-m"
    with pytest.raises(ValueError):
        b.usage_type("eu-west-1", "Train", "m")


class FakePricing:
    def __init__(self, prices: dict[str, float]):
        self.prices, self.calls = prices, []

    def get_products(self, ServiceCode, Filters, MaxResults):
        usage = next(f["Value"] for f in Filters if f["Field"] == "usagetype")
        self.calls.append(usage)
        dim = usage.split("-LORA-")[1].split("-")[0]
        if dim not in self.prices:
            return {"PriceList": []}
        doc = {
            "terms": {"OnDemand": {"t": {"priceDimensions": {"d": {"pricePerUnit": {"USD": str(self.prices[dim])}}}}}}
        }
        return {"PriceList": [json.dumps(doc)]}


def test_get_prices_reads_three_dimensions_and_caches():
    client = FakePricing({"Prefill": 0.12, "Sample": 0.30, "Train": 0.36})
    clock = [1000.0]
    cache = b.PriceCache(ttl_seconds=3600, now=lambda: clock[0])
    assert b.get_prices(ARN, "us-west-2", pricing_client=client, cache=cache) == PRICES
    assert client.calls == [
        "USW2-MultiTurnRFT:Session-LORA-Prefill-openai-reasoning-gpt-oss-20b",
        "USW2-MultiTurnRFT:Session-LORA-Sample-openai-reasoning-gpt-oss-20b",
        "USW2-MultiTurnRFT:Session-LORA-Train-openai-reasoning-gpt-oss-20b",
    ]
    b.get_prices(ARN, "us-west-2", pricing_client=client, cache=cache)
    assert len(client.calls) == 3
    clock[0] += 3601
    b.get_prices(ARN, "us-west-2", pricing_client=client, cache=cache)
    assert len(client.calls) == 6


def test_get_prices_missing_dimension():
    client = FakePricing({"Prefill": 0.12, "Sample": 0.30})
    with pytest.raises(b.PriceNotFound) as ei:
        b.get_prices(ARN, "us-west-2", pricing_client=client, cache=b.PriceCache())
    assert str(ei.value) == (
        "The AWS Price List has no list price for openai-reasoning-gpt-oss-20b in us-west-2 yet, which can happen"
        " for a newly launched model, so the budget can't be checked. Remove max_budget_usd from the config to"
        " train without a budget."
    )


class FailingPricing:
    def get_products(self, ServiceCode, Filters, MaxResults):
        raise RuntimeError("An error occurred (AccessDeniedException) when calling the GetProducts operation")


def test_get_prices_call_failed():
    cache = b.PriceCache()
    with pytest.raises(b.PriceLookupFailed) as ei:
        b.get_prices(ARN, "us-west-2", pricing_client=FailingPricing(), cache=cache)
    assert str(ei.value) == (
        "We couldn't get the list price for openai-reasoning-gpt-oss-20b in us-west-2 from the AWS Price List:"
        " An error occurred (AccessDeniedException) when calling the GetProducts operation, so the budget can't"
        " be checked. Check that your role can call pricing:GetProducts, or remove max_budget_usd from the config"
        " to train without a budget."
    )
    assert isinstance(ei.value.__cause__, RuntimeError)
    assert cache.get(("us-west-2", "openai-reasoning-gpt-oss-20b")) is None


def test_spend_usd():
    assert b.spend_usd(describe(), PRICES) == 0.0
    assert b.spend_usd(describe(1_000_000, 1_000_000, 1_000_000), PRICES) == pytest.approx(0.78)
    assert b.spend_usd({"TrainingSessionDetail": {}}, PRICES) == 0.0
    assert b.spend_usd(describe(1_000_000)["TrainingSessionDetail"], PRICES) == pytest.approx(0.12)


def test_guard_rejects_bad_arguments():
    with pytest.raises(ValueError):
        b.StepBudgetCheck(0, PRICES, 10)
    with pytest.raises(ValueError):
        b.StepBudgetCheck(1.0, PRICES, 0)


def test_guard_logs_projection_and_warns_once(caplog):
    guard = b.StepBudgetCheck(1.0, PRICES, total_steps=10)
    with caplog.at_level(logging.INFO, logger=b.__name__):
        first = guard.check(describe(), 0)
        assert first.spent_usd == 0.0 and first.projected_usd is None and not first.exhausted
        assert first.message == "step 0 | spent $0.0000 | projected n/a for 10 steps | budget $1.0000"

        second = guard.check(describe(sample=1_000_000), 2)  # $0.30 after 2 steps -> $1.50 projected
        assert second.projected_usd == pytest.approx(1.5)
        assert "step 2 | spent $0.3000 | projected $1.5000 for 10 steps" in second.message

        warn = guard.check(describe(sample=3_000_000), 5)  # $0.90 = 90%
        assert not warn.exhausted
        again = guard.check(describe(sample=3_100_000), 6)
        assert not again.exhausted
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert warnings[0].getMessage().endswith("| budget $1.0000 | 80% of budget used")
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.INFO, logging.WARNING, logging.INFO]


def test_guard_exhausted_at_and_above_budget(caplog):
    guard = b.StepBudgetCheck(0.30, PRICES, total_steps=3)
    with caplog.at_level(logging.INFO, logger=b.__name__):
        assert guard.check(describe(sample=1_000_000), 1).exhausted
        assert guard.check(describe(sample=2_000_000), 2).exhausted
    assert all("budget exhausted" in r.getMessage() for r in caplog.records)
    assert all(r.levelno == logging.WARNING for r in caplog.records)


class Reads:
    """A Describe stub that returns the given sample-token counts in order, then repeats the last one."""

    def __init__(self, *samples):
        self.samples, self.calls = list(samples), 0

    async def __call__(self):
        value = self.samples[min(self.calls, len(self.samples) - 1)]
        self.calls += 1
        return describe(sample=value)


async def no_sleep(seconds):
    return None


def test_settled_spend_waits_until_usage_stops_changing():
    import asyncio

    reads = Reads(1_000_000, 1_100_000, 1_100_000)
    spent, settled = asyncio.run(b.settled_spend(reads, PRICES, interval_s=75, max_wait_s=300, sleep=no_sleep))
    assert settled is True
    assert spent == pytest.approx(1_100_000 * 0.30 / 1e6)
    assert reads.calls == 3


def test_settled_spend_gives_up_after_max_wait():
    import asyncio

    reads = Reads(1, 2, 3, 4, 5, 6, 7)
    spent, settled = asyncio.run(b.settled_spend(reads, PRICES, interval_s=75, max_wait_s=150, sleep=no_sleep))
    assert settled is False
    assert reads.calls == 3  # the first read, then one per 75 s interval within 150 s
    assert spent == pytest.approx(3 * 0.30 / 1e6)
