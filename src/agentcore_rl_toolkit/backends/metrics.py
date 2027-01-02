"""Optional training metrics for the SageMaker and Tinker recipes."""

import dataclasses
import logging
import os
import time
from numbers import Real
from pathlib import Path
from typing import Literal

MetricsBackend = Literal["wandb", "mlflow", "none"]


def resolve_backend(backend: MetricsBackend | None, project: str | None) -> MetricsBackend:
    if backend is None:
        return "wandb" if project else "none"
    if backend not in ("wandb", "mlflow", "none"):
        raise ValueError("metrics_backend must be wandb, mlflow or none")
    if backend == "wandb" and not project:
        raise ValueError("metrics_backend=wandb requires wandb_project")
    return backend


class MLflowLogger:
    def __init__(self, name: str):
        try:
            from mlflow.tracking import MlflowClient
        except ImportError as exc:
            raise ImportError("metrics_backend=mlflow requires pip install mlflow-skinny") from exc

        # Own a run without changing the caller's active MLflow run.
        self.client = MlflowClient()
        run = self.client.create_run(os.environ.get("MLFLOW_EXPERIMENT_ID", "0"), run_name=name)
        self.run_id = run.info.run_id

    def log(self, metrics: dict, step: int) -> None:
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        values = [Metric(k, float(v), now, step) for k, v in metrics.items() if isinstance(v, Real)]
        if values:
            self.client.log_batch(self.run_id, metrics=values)

    def checkpoint(self, path: str, updates: int) -> None:
        self.client.set_tag(self.run_id, "checkpoint_path", path)
        self.client.set_tag(self.run_id, "optimizer_steps", str(updates))

    def finish(self, failed: bool = False) -> None:
        self.client.set_terminated(self.run_id, status="FAILED" if failed else "FINISHED")


class WandbLogger:
    def __init__(self, run, *, custom_step: bool):
        self.run = run
        self.custom_step = custom_step

    def log(self, metrics: dict, step: int) -> None:
        if self.custom_step:
            # Tinker publishes training and evaluation independently at the same step.
            self.run.log({**metrics, "step": step})
        else:
            self.run.log(metrics, step=step)

    def checkpoint(self, path: str, updates: int) -> None:
        self.run.summary.update({"checkpoint_path": path, "optimizer_steps": updates})

    def finish(self, failed: bool = False) -> None:
        if failed:
            self.run.finish(exit_code=1)
        else:
            self.run.finish()


def start_metrics(
    backend: MetricsBackend, config, name: str, *, output: Path | None = None
) -> MLflowLogger | WandbLogger | None:
    if backend == "none":
        return None
    if backend == "mlflow":
        return MLflowLogger(name)

    try:
        import wandb
    except ImportError:
        if config.metrics_backend is not None or output is not None:
            raise
        logging.getLogger(__name__).warning("wandb not installed; skipping W&B logging (pip install wandb)")
        return None

    kwargs = {}
    if output is not None:
        kwargs.update(entity=config.wandb_entity, dir=str(output))
    else:
        name = config.wandb_run_name or name
    run = wandb.init(project=config.wandb_project, name=name, config=dataclasses.asdict(config), **kwargs)
    if output is not None:
        try:
            run.define_metric("step")
            run.define_metric("*", step_metric="step")
            (output / "wandb-url.txt").write_text(run.url + "\n")
        except BaseException:
            run.finish(exit_code=1)
            raise
    return WandbLogger(run, custom_step=output is not None)
