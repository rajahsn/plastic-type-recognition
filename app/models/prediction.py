"""Inference persistence model."""

from __future__ import annotations

from datetime import datetime

from app.models.database import db


class PredictionRecord(db.Model):
    """Stored inference result."""

    id = db.Column(db.Integer, primary_key=True)
    image_path = db.Column(db.String(512), nullable=False)
    prediction_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
