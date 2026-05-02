"""Model export utilities."""

from __future__ import annotations

from pathlib import Path

from plastic_detection.utils.yolo import ensure_yolo_config_dir


def export_onnx(model_path: str | Path, imgsz: int = 640, dynamic: bool = True, simplify: bool = True) -> str:
    """Export a YOLOv8 model to ONNX."""
    ensure_yolo_config_dir()
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    return str(model.export(format="onnx", imgsz=imgsz, dynamic=dynamic, simplify=simplify))
