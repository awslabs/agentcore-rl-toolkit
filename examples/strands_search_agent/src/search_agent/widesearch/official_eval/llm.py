"""llm_completion for the official evaluation: Claude Sonnet 4.5 on Bedrock, temperature 0, 10,240 output tokens (the
official default_eval_config: GPT-4.1, temperature 0, 10,240 tokens). It serves the primary-key and column alignment and
the llm_judge columns, which all ask for a ```json block.

The official evaluation scores a table 0 when a judge call raises, and a column 0 when a reply has no JSON. Neither is
the model's fault, so a reply without JSON is asked again (up to MAX_ASKS replies in all), and a judge that fails is
recorded in `failure`, for the caller to fail the episode (reward.py)."""

import threading
import types

import boto3
from botocore.config import Config

from search_agent.widesearch.official_eval.utils import parse_markdown_json

MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
MAX_ASKS = 3
REASK = "Reply with only the JSON object in the format above, in a ```json block."
failure = threading.local()  # .error: the last failed judge call of this thread
_bedrock = None


def _ask(prompt: str) -> str:
    global _bedrock
    if _bedrock is None:
        _bedrock = boto3.client("bedrock-runtime", config=Config(retries={"max_attempts": 8, "mode": "adaptive"}))
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    for _ in range(MAX_ASKS):
        r = _bedrock.converse(modelId=MODEL, messages=messages, inferenceConfig={"maxTokens": 10240, "temperature": 0})
        reply = "".join(b["text"] for b in r["output"]["message"]["content"] if "text" in b).strip()
        if parse_markdown_json(reply) is not None:
            return reply
        messages += [
            {"role": "assistant", "content": [{"text": reply or "(empty)"}]},
            {"role": "user", "content": [{"text": REASK}]},
        ]
    raise RuntimeError(f"no JSON in {MAX_ASKS} replies: {reply[-200:]!r}")


def llm_completion(messages: str, model_config_name=None):
    try:
        return types.SimpleNamespace(content=_ask(messages))
    except Exception as e:
        failure.error = e
        raise
