"""Model service singleton for Flask."""

from __future__ import annotations

import os
from functools import lru_cache

from plastic_detection.modeling.classification import PlasticTypeClassifier
from plastic_detection.modeling.inference import PlasticDetector


@lru_cache(maxsize=1)
def get_detector() -> PlasticDetector | PlasticTypeClassifier:
    """Load the selected model once per process."""
    task = os.getenv("PLASTIC_TASK", "classify").lower()
    confidence = float(os.getenv("PLASTIC_CONF_THRESHOLD", "0.25"))
    device = os.getenv("PLASTIC_DEVICE", "auto")
    if task in {"classify", "classification", "recognize", "recognition"}:
        model_path = os.getenv("PLASTIC_MODEL_PATH", "runs/classify/plastic_type_classifier/weights/best.pt")
        top_k = int(os.getenv("PLASTIC_TOP_K", "5"))
        return PlasticTypeClassifier(model_path=model_path, device=device, top_k=top_k)
    model_path = os.getenv("PLASTIC_MODEL_PATH", "runs/detect/plastic_yolov8_baseline/weights/best.pt")
    return PlasticDetector(model_path=model_path, confidence=confidence, device=device)
