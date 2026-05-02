"""Modular inference service for plastic detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from plastic_detection.constants import ID_TO_CLASS
from plastic_detection.utils.device import resolve_device
from plastic_detection.utils.yolo import ensure_yolo_config_dir


@dataclass(frozen=True)
class Detection:
    """Single model detection."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


class PlasticDetector:
    """YOLOv8 detector with CPU/GPU fallback and batch support."""

    def __init__(self, model_path: str | Path, confidence: float = 0.25, device: str = "auto") -> None:
        self.model_path = str(model_path)
        self.confidence = confidence
        self.device = resolve_device(device)
        ensure_yolo_config_dir()
        from ultralytics import YOLO

        self.model = YOLO(self.model_path)

    def predict_image(self, image_path: str | Path) -> list[Detection]:
        """Run inference for a single image."""
        return self.predict_batch([image_path])[0]

    def predict_batch(self, image_paths: Iterable[str | Path]) -> list[list[Detection]]:
        """Run inference for multiple images."""
        results = self.model.predict(
            source=[str(path) for path in image_paths],
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        return [self._parse_result(result) for result in results]

    @staticmethod
    def _parse_result(result) -> list[Detection]:
        detections: list[Detection] = []
        boxes = result.boxes
        for xyxy, cls_id, confidence in zip(boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()):
            class_id = int(cls_id)
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=ID_TO_CLASS.get(class_id, str(class_id)),
                    confidence=float(confidence),
                    bbox_xyxy=[float(value) for value in xyxy.tolist()],
                )
            )
        return detections

    def predict_json(self, image_path: str | Path) -> list[dict]:
        """Return JSON-serializable detections."""
        return [asdict(detection) for detection in self.predict_image(image_path)]
