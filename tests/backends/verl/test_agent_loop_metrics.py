"""reduce_session_metrics: the agent_loop/* series AgentLoopMetricsMixin logs per step."""

import pytest

pytest.importorskip("transfer_queue")

from agentcore_rl_toolkit.backends.verl.trainer_mixins.agent_loop_metrics import (  # noqa: E402
    reduce_session_metrics,
)


def _ef(sid, source=None, **metrics):
    ef = {"acr_session_id": sid, "metrics": metrics}
    if source is not None:
        ef["data_source"] = source
    return ef


def test_sessions_are_counted_once_and_reduced_overall():
    out = reduce_session_metrics(
        [
            _ef("a", reward=1.0, num_trace_records=2.0),
            _ef("a", reward=1.0, num_trace_records=2.0),  # second trajectory of session a
            _ef("b", reward=0.0, num_trace_records=1.0),
            "not a dict",
        ]
    )
    assert out["agent_loop/reward/mean"] == 0.5  # a once, b; the row without metrics is skipped
    assert out["agent_loop/num_trace_records/sum"] == 3.0
    assert not any(k.startswith("agent_loop/by_data_source/") for k in out)


def test_metrics_are_also_reduced_per_data_source():
    out = reduce_session_metrics(
        [
            _ef("a", "claude_code", reward=1.0, linear_healer_nonlinear=2.0),
            _ef("b", "claude_code", reward=0.0, linear_healer_nonlinear=0.0),
            _ef("c", "org/mini", reward=0.5, when="2026-01-01"),
        ]
    )
    cc = "agent_loop/by_data_source/claude_code"
    assert out[f"{cc}/sessions"] == 2.0
    assert out[f"{cc}/reward/mean"] == 0.5
    assert out[f"{cc}/linear_healer_nonlinear/sum"] == 2.0
    assert f"{cc}/reward/min" not in out  # per-source series keep mean and sum only
    # a source may contain "/"; non-numeric session meta is skipped
    assert out["agent_loop/by_data_source/org/mini/reward/mean"] == 0.5
    assert "agent_loop/by_data_source/org/mini/when/mean" not in out
    assert out["agent_loop/reward/mean"] == 0.5


def test_empty_batch_has_no_series():
    assert reduce_session_metrics([]) == {}
