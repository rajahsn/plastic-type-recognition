"""Converters from common annotation formats to YOLO labels."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from plastic_detection.constants import CLASS_TO_ID
from plastic_detection.data.schema import Annotation, BoundingBox


def normalize_label(label: str, alias_map: dict[str, str]) -> str | None:
    """Map a raw label to PET, HDPE, or PVC."""
    normalized = label.strip().lower().replace("-", " ").replace("_", " ")
    return alias_map.get(normalized)


def build_alias_map(classes_config: dict) -> dict[str, str]:
    """Build a lookup from aliases to canonical class names."""
    alias_map: dict[str, str] = {}
    for class_name, metadata in classes_config["classes"].items():
        alias_map[class_name.lower()] = class_name
        for alias in metadata.get("aliases", []):
            alias_map[alias.lower().replace("-", " ").replace("_", " ")] = class_name
    return alias_map


def parse_voc_xml(path: str | Path, image_dir: str | Path, alias_map: dict[str, str]) -> list[Annotation]:
    """Parse Pascal VOC XML annotations."""
    xml_path = Path(path)
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename")
    if not filename:
        raise ValueError(f"Missing filename in {xml_path}")
    image_path = Path(image_dir) / filename
    annotations: list[Annotation] = []
    for obj in root.findall("object"):
        raw_name = obj.findtext("name") or ""
        class_name = normalize_label(raw_name, alias_map)
        if class_name is None:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        bbox = BoundingBox(
            xmin=float(box.findtext("xmin", "0")),
            ymin=float(box.findtext("ymin", "0")),
            xmax=float(box.findtext("xmax", "0")),
            ymax=float(box.findtext("ymax", "0")),
        )
        annotations.append(Annotation(image_path=image_path, class_name=class_name, bbox=bbox))
    return annotations


def parse_coco_json(path: str | Path, image_dir: str | Path, alias_map: dict[str, str]) -> list[Annotation]:
    """Parse COCO JSON annotations."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    categories = {item["id"]: normalize_label(item["name"], alias_map) for item in data["categories"]}
    images = {item["id"]: item["file_name"] for item in data["images"]}
    annotations: list[Annotation] = []
    for item in data["annotations"]:
        class_name = categories.get(item["category_id"])
        if class_name is None:
            continue
        x, y, width, height = item["bbox"]
        bbox = BoundingBox(xmin=x, ymin=y, xmax=x + width, ymax=y + height)
        annotations.append(
            Annotation(image_path=Path(image_dir) / images[item["image_id"]], class_name=class_name, bbox=bbox)
        )
    return annotations


def write_yolo_example(
    image_path: Path,
    annotations: list[Annotation],
    output_image_path: Path,
    output_label_path: Path,
) -> None:
    """Copy an image and write its YOLO-format annotation file."""
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    output_label_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, output_image_path)

    with Image.open(image_path) as image:
        width, height = image.size

    lines = []
    for annotation in annotations:
        if annotation.class_name not in CLASS_TO_ID:
            continue
        x_center, y_center, box_width, box_height = annotation.bbox.to_yolo(width, height)
        values = [x_center, y_center, box_width, box_height]
        values = [min(max(value, 0.0), 1.0) for value in values]
        lines.append(f"{CLASS_TO_ID[annotation.class_name]} " + " ".join(f"{value:.6f}" for value in values))

    output_label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
