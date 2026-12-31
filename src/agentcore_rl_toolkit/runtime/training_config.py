"""The ``_config`` field a training caller adds to each task its agent receives.

The agent reads its model endpoint from ``payload["_config"]``: ``base_url`` (an
OpenAI-compatible API root), ``model_id``, and the ``api_key`` that endpoint expects.
See ``designs/agentcore_runtime_app.md``.
"""

from typing import Any

from .protocol import ENVELOPE_KEY

CONFIG_KEY = "_config"


def validate_task(task: Any) -> dict[str, Any]:
    """Return ``task`` if it is a JSON object that sets none of the fields its caller adds."""
    if not isinstance(task, dict):
        raise TypeError(f"Task must be a JSON object, got {type(task).__name__}")
    for key in (CONFIG_KEY, ENVELOPE_KEY):
        if key in task:
            raise ValueError(f"Task must not contain reserved field {key!r}")
    return task


def with_training_config(task: Any, *, base_url: str, model_id: str, api_key: str) -> dict[str, Any]:
    """``task`` with ``_config`` added, after ``validate_task``."""
    return {**validate_task(task), CONFIG_KEY: {"base_url": base_url, "model_id": model_id, "api_key": api_key}}
