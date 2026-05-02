"""REST API routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from app.services.detector_service import get_detector
from app.services.persistence import save_prediction
from app.utils.images import save_upload

api_bp = Blueprint("api", __name__)


@api_bp.post("/predict")
def predict() -> tuple:
    """Predict objects in an uploaded image."""
    if "image" not in request.files:
        return jsonify({"error": "Missing image file field named 'image'"}), 400
    try:
        image_path = save_upload(request.files["image"], current_app.config["UPLOAD_FOLDER"])
        predictions = get_detector().predict_json(image_path)
        record = save_prediction(str(image_path), predictions)
        return jsonify({"id": record.id, "image_path": str(image_path), "predictions": predictions}), 200
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
