"""The model of an invocation's `_config`: an OpenAI-compatible endpoint (base_url: the rollout gateway in training,
or vLLM) or, without base_url, a Bedrock model."""

from botocore.config import Config
from strands.models import BedrockModel
from strands.models.openai import OpenAIModel


def make_model(config: dict, max_tokens: int):
    sampling = config.get("sampling_params", {})
    if config.get("base_url"):
        return OpenAIModel(
            client_args={"api_key": config.get("api_key") or "EMPTY", "base_url": config["base_url"]},
            model_id=config["model_id"],
            params={"max_tokens": max_tokens, **sampling},
        )
    return BedrockModel(
        model_id=config["model_id"],
        region_name=config.get("region", "us-west-2"),
        boto_client_config=Config(read_timeout=600),  # a long turn can think for minutes before it streams
        max_tokens=max_tokens,
        additional_request_fields=config.get("bedrock_fields"),
        **sampling,
    )
