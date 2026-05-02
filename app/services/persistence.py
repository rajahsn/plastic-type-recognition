"""Persistence helpers for inference results."""

from __future__ import annotations

import json

from app.models.database import db
from app.models.prediction import PredictionRecord


def save_prediction(image_path: str, predictions: list[dict]) -> PredictionRecord:
    """Persist a prediction record."""
    record = PredictionRecord(image_path=image_path, prediction_json=json.dumps(predictions))
    db.session.add(record)
    db.session.commit()
    return record
