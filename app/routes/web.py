"""HTML web routes."""

from __future__ import annotations

import json

from flask import Blueprint, current_app, render_template, request, url_for

from app.services.detector_service import get_detector
from app.services.persistence import save_prediction
from app.utils.images import draw_detections, save_upload
from plastic_detection.recycling import get_recycling_guidance

web_bp = Blueprint("web", __name__)


@web_bp.route("/", methods=["GET", "POST"])
def index():
    """Render upload UI and handle browser uploads."""
    if request.method == "GET":
        return render_template("index.html")
    context = {}
    try:
        image_path = save_upload(request.files["image"], current_app.config["UPLOAD_FOLDER"])
        predictions = get_detector().predict_json(image_path)
        for prediction in predictions:
            prediction["recycling"] = get_recycling_guidance(str(prediction["class_name"]))
            for item in prediction.get("top_predictions", []):
                item["recycling"] = get_recycling_guidance(str(item["class_name"]))
        output_path = draw_detections(image_path, predictions, current_app.config["OUTPUT_FOLDER"])
        save_prediction(str(image_path), predictions)
        context = {
            "predictions": predictions,
            "predictions_json": json.dumps(predictions),
            "upload_url": url_for("web.static_file", folder="uploads", filename=image_path.name),
            "image_url": url_for("web.static_file", folder="outputs", filename=output_path.name),
        }
    except Exception as exc:
        context = {"error": str(exc)}
    return render_template("index.html", **context)


@web_bp.get("/files/<folder>/<filename>")
def static_file(folder: str, filename: str):
    """Serve generated uploads and outputs during local development."""
    from flask import send_from_directory

    if folder == "outputs":
        root = current_app.config["OUTPUT_FOLDER"]
    elif folder == "uploads":
        root = current_app.config["UPLOAD_FOLDER"]
    else:
        return {"error": "Unknown file folder"}, 404
    return send_from_directory(root, filename)
