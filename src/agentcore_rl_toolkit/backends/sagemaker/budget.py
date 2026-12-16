"""Dollar budget for a SageMaker Training Session.

Spend is ``DescribeTrainingSession.BillableTokenUsage`` priced at the model's public list price
(Price List API, cached for an hour). Prices are USD per 1M tokens for the three billed
dimensions; the usage type is ``<region prefix>MultiTurnRFT:Session-LORA-{Prefill|Sample|Train}-<model id>``.
"""

import asyncio
import dataclasses
import json
import logging
import time

logger = logging.getLogger(__name__)

DIMS = ("prefill", "sample", "train")
PRICE_DIM = {"prefill": "Prefill", "sample": "Sample", "train": "Train"}
USAGE_KEY = {"prefill": "PrefillTokenCount", "sample": "SampleTokenCount", "train": "TrainingTokenCount"}
REGION_PREFIX = {"us-east-1": "USE1-", "us-west-2": "USW2-", "ap-south-1": "APS3-"}


class PriceNotFound(LookupError):
    pass


class PriceLookupFailed(RuntimeError):
    pass


@dataclasses.dataclass(frozen=True)
class Prices:
    """USD per 1M tokens."""

    prefill: float
    sample: float
    train: float

    def per_token(self, dim: str) -> float:
        return getattr(self, dim) / 1e6


def model_id_from_arn(model: str) -> str:
    """Hub-content ARN -> model id; a bare model id passes through."""
    sep = "/Model/"
    if sep not in model:
        if not model or ":" in model or "/" in model:
            raise ValueError(f"not a hub-content ARN or model id: {model}")
        return model
    tail = model.split(sep, 1)[1]
    model_id = tail.rsplit("/", 1)[0] if "/" in tail else tail
    if not model_id:
        raise ValueError(f"empty model id in {model}")
    return model_id


def usage_type(region: str, dim: str, model_id: str) -> str:
    if region not in REGION_PREFIX:
        raise ValueError(f"no Price List usage prefix known for {region}")
    return f"{REGION_PREFIX[region]}MultiTurnRFT:Session-LORA-{dim}-{model_id}"


class PriceCache:
    def __init__(self, ttl_seconds: float = 3600, now=time.time):
        self.ttl, self.now, self._entries = ttl_seconds, now, {}

    def get(self, key):
        hit = self._entries.get(key)
        return hit[1] if hit and hit[0] > self.now() else None

    def put(self, key, value):
        self._entries[key] = (self.now() + self.ttl, value)


_CACHE = PriceCache()


def _price_list_lookup(client, region: str, usage: str) -> float | None:
    filters = [
        {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region},
        {"Type": "TERM_MATCH", "Field": "usagetype", "Value": usage},
    ]
    response = client.get_products(ServiceCode="AmazonSageMaker", Filters=filters, MaxResults=1)
    for doc in response.get("PriceList", []):
        doc = json.loads(doc) if isinstance(doc, str) else doc
        for term in doc["terms"].get("OnDemand", {}).values():
            for dimension in term["priceDimensions"].values():
                return float(dimension["pricePerUnit"]["USD"])
    return None


def get_prices(model: str, region: str, pricing_client=None, cache: PriceCache | None = None) -> Prices:
    """List prices for ``model`` (hub-content ARN or model id) in ``region``."""
    model_id = model_id_from_arn(model)
    cache = cache or _CACHE
    key = (region, model_id)
    hit = cache.get(key)
    if hit:
        return hit
    if pricing_client is None:
        import boto3

        pricing_client = boto3.client("pricing", region_name="us-east-1")  # Price List is only served from us-east-1
    found = {}
    for dim in DIMS:
        usage = usage_type(region, PRICE_DIM[dim], model_id)
        try:
            price = _price_list_lookup(pricing_client, region, usage)
        except Exception as exc:
            raise PriceLookupFailed(
                f"We couldn't get the list price for {model_id} in {region} from the AWS Price List: {exc}, so the"
                " budget can't be checked. Check that your role can call pricing:GetProducts, or remove"
                " max_budget_usd from the config to train without a budget."
            ) from exc
        if price is None:
            raise PriceNotFound(
                f"The AWS Price List has no list price for {model_id} in {region} yet, which can happen for a newly"
                " launched model, so the budget can't be checked. Remove max_budget_usd from the config to train"
                " without a budget."
            )
        found[dim] = price
    prices = Prices(**found)
    cache.put(key, prices)
    return prices


def spend_usd(describe_response: dict, prices: Prices) -> float:
    """Dollars at list price for the BillableTokenUsage in a DescribeTrainingSession response."""
    detail = describe_response.get("TrainingSessionDetail", describe_response) or {}
    usage = detail.get("BillableTokenUsage") or {}
    return sum(int(usage.get(USAGE_KEY[dim]) or 0) * prices.per_token(dim) for dim in DIMS)


async def settled_spend(describe, prices: Prices, *, interval_s: float, max_wait_s: float, sleep=None):
    """Read spend until two reads ``interval_s`` apart agree, for at most ``max_wait_s``.

    Work in flight when a session stops is counted about a minute later, so one read right after
    the stop is lower than the bill. Returns ``(spent_usd, settled)``; ``settled`` is False when the
    usage was still changing at the last read. ``describe`` is an async callable returning a
    DescribeTrainingSession response.
    """
    sleep = sleep or asyncio.sleep
    rereads = max(1, int(max_wait_s // interval_s)) if interval_s > 0 else 1
    spent = spend_usd(await describe(), prices)
    for _ in range(rereads):
        await sleep(interval_s)
        latest = spend_usd(await describe(), prices)
        if latest == spent:
            return spent, True
        spent = latest
    return spent, False


@dataclasses.dataclass(frozen=True)
class BudgetStatus:
    step: int
    spent_usd: float
    projected_usd: float | None
    exhausted: bool
    message: str


class StepBudgetCheck:
    """Decide before each step whether a run may continue under ``max_budget_usd``.

    ``check`` is called with the Describe response taken before step ``step`` (0-based); ``spent``
    then covers the ``step`` steps already completed, which is what the projection extrapolates.
    """

    def __init__(self, max_budget_usd: float, prices: Prices, total_steps: int, warn_fraction: float = 0.8):
        if max_budget_usd <= 0:
            raise ValueError("max_budget_usd must be > 0")
        if total_steps < 1:
            raise ValueError("total_steps must be >= 1")
        self.max_budget_usd = max_budget_usd
        self.prices = prices
        self.total_steps = total_steps
        self.warn_fraction = warn_fraction
        self._warned = False

    def check(self, describe_response: dict, step: int) -> BudgetStatus:
        spent = spend_usd(describe_response, self.prices)
        projected = spent / step * self.total_steps if step > 0 else None
        projected_text = f"${projected:.4f}" if projected is not None else "n/a"
        message = (
            f"step {step} | spent ${spent:.4f} | projected {projected_text} for {self.total_steps} steps"
            f" | budget ${self.max_budget_usd:.4f}"
        )
        exhausted = spent >= self.max_budget_usd
        if exhausted:
            logger.warning("%s | budget exhausted", message)
        elif not self._warned and spent >= self.warn_fraction * self.max_budget_usd:
            self._warned = True
            logger.warning("%s | %.0f%% of budget used", message, 100 * self.warn_fraction)
        else:
            logger.info(message)
        return BudgetStatus(step, spent, projected, exhausted, message)
