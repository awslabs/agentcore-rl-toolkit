import pytest

from agentcore_rl_toolkit.runtime.training_config import validate_task, with_training_config

TASK = {"prompt": "What is 7 + 5?", "answer": "12"}


def test_with_training_config_adds_config_and_keeps_task():
    task = with_training_config(TASK, base_url="http://10.0.0.5:8000/v1", model_id="m", api_key="sid")

    assert task == {**TASK, "_config": {"base_url": "http://10.0.0.5:8000/v1", "model_id": "m", "api_key": "sid"}}
    assert "_config" not in TASK


@pytest.mark.parametrize("key", ["_config", "_agentcore_runtime"])
def test_reserved_fields_are_rejected(key):
    with pytest.raises(ValueError, match=f"reserved field '{key}'"):
        with_training_config({**TASK, key: {}}, base_url="u", model_id="m", api_key="k")


@pytest.mark.parametrize("task", [None, "prompt", ["prompt"]])
def test_non_object_tasks_are_rejected(task):
    with pytest.raises(TypeError, match="JSON object"):
        validate_task(task)


def test_validate_task_returns_the_task():
    assert validate_task(TASK) is TASK
