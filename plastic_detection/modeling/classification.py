"""Training and inference for plastic type image classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from plastic_detection.data.classification import prepare_ultralytics_classification_dataset
from plastic_detection.tracking import ExperimentTracker
from plastic_detection.utils.config import load_yaml
from plastic_detection.utils.device import resolve_device
from plastic_detection.utils.reproducibility import seed_everything
from plastic_detection.utils.yolo import ensure_yolo_config_dir


@dataclass(frozen=True)
class ClassificationPrediction:
    """Single image-level plastic type prediction."""

    class_id: int
    class_name: str
    confidence: float
    top_predictions: list[dict[str, float | int | str]]


def train_classifier_from_config(config_path: str | Path) -> dict[str, Any]:
    """Train a YOLOv8 classification model from a folder dataset."""
    config = load_yaml(config_path)
    seed_everything(int(config.get("seed", 42)))
    device = resolve_device(str(config.get("device", "auto")))
    ensure_yolo_config_dir()

    data_root = prepare_ultralytics_classification_dataset(
        source_root=config.get("source_data", "data"),
        output_root=config.get("data", "data/processed/plastic_cls"),
        overwrite=bool(config.get("overwrite_prepared_data", False)),
    )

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
            "source_data",
            "overwrite_prepared_data",
        }
    }
    yolo_args["data"] = str(data_root)
    yolo_args["device"] = device

    model = YOLO(str(config.get("model", "yolov8n-cls.pt")))
    with ExperimentTracker(
        experiment_name=str(config.get("experiment_name", "plastic_type_classifier")),
        tracking_uri=config.get("mlflow_tracking_uri", "mlruns"),
    ) as tracker:
        tracker.log_params({**config, "prepared_data": str(data_root)})
        results = model.train(**yolo_args)
        metrics = getattr(results, "results_dict", {}) or {}
        tracker.log_metrics({str(key): float(value) for key, value in metrics.items() if isinstance(value, (int, float))})
        save_dir = Path(getattr(results, "save_dir", ""))
        if save_dir.exists():
            for artifact in ["results.csv", "args.yaml", "weights/best.pt", "weights/last.pt"]:
                tracker.log_artifact(save_dir / artifact)
        return {"save_dir": str(save_dir), "metrics": metrics, "prepared_data": str(data_root)}


class PlasticTypeClassifier:
    """YOLOv8 classifier for image-level plastic type recognition."""

    def __init__(self, model_path: str | Path, device: str = "auto", top_k: int = 5) -> None:
        self.model_path = str(model_path)
        self.device = resolve_device(device)
        self.top_k = top_k
        ensure_yolo_config_dir()
        from ultralytics import YOLO

        self.model = YOLO(self.model_path)

    def predict_image(self, image_path: str | Path) -> ClassificationPrediction:
        """Recognize the plastic type in a single image."""
        result = self.model.predict(source=str(image_path), device=self.device, verbose=False)[0]
        probs = result.probs
        if probs is None:
            raise ValueError("Model did not return classification probabilities")

        names = result.names
        top_indices = [int(index) for index in probs.top5[: self.top_k]]
        confidences = [float(probs.data[index].cpu().item()) for index in top_indices]
        top_predictions = [
            {"class_id": class_id, "class_name": str(names[class_id]), "confidence": confidence}
            for class_id, confidence in zip(top_indices, confidences)
        ]
        best = top_predictions[0]
        return ClassificationPrediction(
            class_id=int(best["class_id"]),
            class_name=str(best["class_name"]),
            confidence=float(best["confidence"]),
            top_predictions=top_predictions,
        )

    def predict_json(self, image_path: str | Path) -> list[dict]:
        """Return JSON-serializable image-level predictions."""
        return [asdict(self.predict_image(image_path))]
