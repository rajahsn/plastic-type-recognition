"""YOLOv8 training workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from plastic_detection.tracking import ExperimentTracker
from plastic_detection.utils.config import load_yaml
from plastic_detection.utils.device import resolve_device
from plastic_detection.utils.reproducibility import seed_everything
from plastic_detection.utils.yolo import ensure_yolo_config_dir


def train_from_config(config_path: str | Path) -> dict[str, Any]:
    """Train YOLOv8 from a YAML configuration."""
    config = load_yaml(config_path)
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(str(config.get("device", "auto")))
    ensure_yolo_config_dir()
    from ultralytics import YOLO

    yolo_args = {
        key: value
        for key, value in config.items()
        if key
        not in {
            "experiment_name",
            "model",
            "mlflow_tracking_uri",
            "tags",
            "device",
        }
    }
    yolo_args["device"] = device

    model = YOLO(str(config["model"]))
    with ExperimentTracker(
        experiment_name=str(config.get("experiment_name", "plastic_detection")),
        tracking_uri=config.get("mlflow_tracking_uri", "mlruns"),
    ) as tracker:
        tracker.log_params(config)
        results = model.train(**yolo_args)
        metrics = getattr(results, "results_dict", {}) or {}
        tracker.log_metrics({str(key): float(value) for key, value in metrics.items() if isinstance(value, (int, float))})
        save_dir = Path(getattr(results, "save_dir", ""))
        if save_dir.exists():
            for artifact in ["results.csv", "args.yaml", "weights/best.pt", "weights/last.pt"]:
                tracker.log_artifact(save_dir / artifact)
        return {"save_dir": str(save_dir), "metrics": metrics}
