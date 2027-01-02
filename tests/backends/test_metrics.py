"""Training metrics selection and optional SDK contracts."""

import sys
from dataclasses import dataclass
from unittest.mock import Mock

import pytest

from agentcore_rl_toolkit.backends.metrics import resolve_backend, start_metrics


@dataclass
class Config:
    wandb_project: str = "project"
    wandb_entity: str = "team"


def test_backend_selection():
    assert resolve_backend(None, "") == "none"
    assert resolve_backend(None, "project") == "wandb"
    assert resolve_backend("none", "project") == "none"
    assert resolve_backend("mlflow", "project") == "mlflow"
    assert resolve_backend("wandb", "project") == "wandb"
    with pytest.raises(ValueError, match="wandb_project"):
        resolve_backend("wandb", None)
    with pytest.raises(ValueError, match="metrics_backend"):
        resolve_backend("unknown", None)


def test_tinker_wandb_preserves_custom_step_and_checkpoint(monkeypatch, tmp_path):
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    run = wandb.init.return_value
    run.url = "https://example.org/run"
    run.summary = {}
    tracker = start_metrics("wandb", Config(), "experiment", output=tmp_path)
    tracker.log({"eval/reward_mean": 0.5}, step=1)
    tracker.checkpoint("checkpoint", 1)
    tracker.finish(failed=True)

    assert (tmp_path / "wandb-url.txt").read_text() == run.url + "\n"
    assert wandb.init.call_args.kwargs["entity"] == "team"
    run.define_metric.assert_any_call("*", step_metric="step")
    run.log.assert_called_once_with({"eval/reward_mean": 0.5, "step": 1})
    assert run.summary == {"checkpoint_path": "checkpoint", "optimizer_steps": 1}
    run.finish.assert_called_once_with(exit_code=1)


def test_missing_mlflow_is_only_an_error_when_selected(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow.tracking", None)
    assert start_metrics("none", Config(), "experiment") is None
    with pytest.raises(ImportError, match="mlflow-skinny"):
        start_metrics("mlflow", Config(), "experiment")


@pytest.mark.parametrize("failed, status", [(False, "FINISHED"), (True, "FAILED")])
def test_mlflow_logs_numeric_metrics_and_ends_its_own_run(monkeypatch, failed, status):
    tracking = Mock()
    entities = Mock()
    monkeypatch.setitem(sys.modules, "mlflow.tracking", tracking)
    monkeypatch.setitem(sys.modules, "mlflow.entities", entities)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "42")
    client = tracking.MlflowClient.return_value
    client.create_run.return_value.info.run_id = "id"

    tracker = start_metrics("mlflow", Config(), "session")
    tracker.log({"eval/reward_mean": None, "eval/failed_episodes": 2}, step=3)
    tracker.checkpoint("checkpoint", 2)
    tracker.finish(failed=failed)

    client.create_run.assert_called_once_with("42", run_name="session")
    entities.Metric.assert_called_once()
    key, value, _, step = entities.Metric.call_args.args
    assert (key, value, step) == ("eval/failed_episodes", 2, 3)
    client.log_batch.assert_called_once_with("id", metrics=[entities.Metric.return_value])
    client.set_tag.assert_any_call("id", "checkpoint_path", "checkpoint")
    client.set_terminated.assert_called_once_with("id", status=status)
