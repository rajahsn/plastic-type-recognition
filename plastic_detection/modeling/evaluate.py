"""Research-oriented evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from plastic_detection.constants import CLASS_NAMES, ID_TO_CLASS
from plastic_detection.tracking import ExperimentTracker
from plastic_detection.utils.device import resolve_device
from plastic_detection.utils.yolo import ensure_yolo_config_dir


def _labels_from_yolo_file(label_path: Path) -> list[int]:
    if not label_path.exists():
        return []
    labels = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            labels.append(int(parts[0]))
    return labels


def evaluate_model(
    model_path: str | Path,
    dataset_yaml: str | Path,
    output_dir: str | Path = "results/evaluation",
    split: str = "test",
    conf: float = 0.25,
    device: str = "auto",
) -> dict[str, Any]:
    """Evaluate YOLOv8 and write metrics, confusion matrix, and error analysis."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_yolo_config_dir()
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    resolved_device = resolve_device(device)

    validation = model.val(data=str(dataset_yaml), split=split, conf=conf, device=resolved_device, plots=True)
    metrics = getattr(validation, "results_dict", {}) or {}
    metrics_json = output_dir / "metrics.json"
    metrics_json.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    class_report_path = output_dir / "classification_report.json"
    error_csv_path = output_dir / "error_analysis.csv"

    try:
        import yaml

        data_config = yaml.safe_load(Path(dataset_yaml).read_text(encoding="utf-8"))
        dataset_root = Path(data_config["path"])
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        rows = []
        y_true: list[int] = []
        y_pred: list[int] = []
        for prediction in model.predict(source=str(image_dir), conf=conf, device=resolved_device, verbose=False):
            stem = Path(prediction.path).stem
            true_labels = _labels_from_yolo_file(label_dir / f"{stem}.txt")
            pred_labels = [int(cls_id) for cls_id in prediction.boxes.cls.cpu().numpy().tolist()]
            max_len = max(len(true_labels), len(pred_labels))
            for index in range(max_len):
                true_label = true_labels[index] if index < len(true_labels) else -1
                pred_label = pred_labels[index] if index < len(pred_labels) else -1
                rows.append(
                    {
                        "image": Path(prediction.path).name,
                        "true": ID_TO_CLASS.get(true_label, "MISSING"),
                        "predicted": ID_TO_CLASS.get(pred_label, "MISSING"),
                        "is_error": true_label != pred_label,
                    }
                )
                if true_label >= 0 and pred_label >= 0:
                    y_true.append(true_label)
                    y_pred.append(pred_label)
        pd.DataFrame(rows).to_csv(error_csv_path, index=False)
        if y_true and y_pred:
            report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
            class_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
            metrics.update({"macro_precision": precision, "macro_recall": recall, "macro_f1": f1})
            matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
            plt.figure(figsize=(7, 6))
            sns.heatmap(matrix, annot=True, fmt="d", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap="Blues")
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.tight_layout()
            plt.savefig(output_dir / "confusion_matrix.png", dpi=200)
            plt.close()
    except Exception as exc:
        (output_dir / "evaluation_warning.txt").write_text(str(exc), encoding="utf-8")

    with ExperimentTracker("plastic_detection_evaluation") as tracker:
        tracker.log_metrics({str(key): float(value) for key, value in metrics.items() if isinstance(value, (int, float))})
        for artifact in [metrics_json, class_report_path, error_csv_path, output_dir / "confusion_matrix.png"]:
            tracker.log_artifact(artifact)
    return metrics
