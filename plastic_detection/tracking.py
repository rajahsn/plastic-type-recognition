"""Experiment tracking helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class ExperimentTracker:
    """Thin MLflow wrapper with graceful fallback when MLflow is unavailable."""

    def __init__(self, experiment_name: str, tracking_uri: str | None = "mlruns") -> None:
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.mlflow = None

    def __enter__(self) -> "ExperimentTracker":
        try:
            import mlflow

            if self.tracking_uri:
                mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment_name)
            mlflow.start_run()
            self.mlflow = mlflow
        except Exception:
            self.mlflow = None
        return self

    def __exit__(self, *_: object) -> None:
        if self.mlflow:
            self.mlflow.end_run()

    def log_params(self, params: dict[str, Any]) -> None:
        if self.mlflow:
            self.mlflow.log_params({key: str(value) for key, value in params.items() if not isinstance(value, dict)})

    def log_metrics(self, metrics: dict[str, float]) -> None:
        if self.mlflow:
            self.mlflow.log_metrics(metrics)

    def log_artifact(self, path: str | Path) -> None:
        if self.mlflow and Path(path).exists():
            self.mlflow.log_artifact(str(path))
