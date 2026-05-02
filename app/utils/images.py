"""Image upload and rendering helpers."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import cv2
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}


def is_allowed_file(filename: str) -> bool:
    """Return whether the uploaded filename is an accepted image type."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_upload(file: FileStorage, upload_folder: str) -> Path:
    """Save an uploaded file with a collision-resistant name."""
    if not file.filename or not is_allowed_file(file.filename):
        raise ValueError("Unsupported image type")
    filename = secure_filename(file.filename)
    suffix = Path(filename).suffix
    output_path = Path(upload_folder) / f"{Path(filename).stem}_{uuid4().hex[:10]}{suffix}"
    file.save(output_path)
    return output_path


def draw_detections(image_path: str | Path, predictions: list[dict], output_folder: str | Path) -> Path:
    """Draw prediction boxes or an image-level classification label on an image."""
    image_path = Path(image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    for prediction in predictions:
        if "bbox_xyxy" not in prediction:
            label = f"{prediction['class_name']} {prediction['confidence']:.2f}"
            cv2.rectangle(image, (0, 0), (image.shape[1], 42), (35, 135, 240), -1)
            cv2.putText(image, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            continue
        x1, y1, x2, y2 = [int(value) for value in prediction["bbox_xyxy"]]
        label = f"{prediction['class_name']} {prediction['confidence']:.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), (35, 135, 240), 2)
        cv2.putText(image, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (35, 135, 240), 2)
    output_path = Path(output_folder) / f"{image_path.stem}_pred.jpg"
    cv2.imwrite(str(output_path), image)
    return output_path
