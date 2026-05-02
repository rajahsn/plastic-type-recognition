"""High-level dataset preparation workflow."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from plastic_detection.constants import CLASS_NAMES
from plastic_detection.data.augmentation import oversample_minority_classes
from plastic_detection.data.converters import build_alias_map, parse_coco_json, parse_voc_xml, write_yolo_example
from plastic_detection.data.schema import Annotation
from plastic_detection.data.split import group_annotations_by_image, stratified_split
from plastic_detection.utils.config import load_yaml, write_yaml
from plastic_detection.utils.logging import get_logger

LOGGER = get_logger(__name__)


def discover_annotations(raw_root: Path, alias_map: dict[str, str]) -> list[Annotation]:
    """Discover Pascal VOC XML and COCO JSON annotation files under raw_root."""
    annotations: list[Annotation] = []
    for xml_path in raw_root.rglob("*.xml"):
        annotations.extend(parse_voc_xml(xml_path, xml_path.parent, alias_map))
    for json_path in raw_root.rglob("*.json"):
        try:
            annotations.extend(parse_coco_json(json_path, json_path.parent, alias_map))
        except Exception as exc:
            LOGGER.warning("Skipping non-COCO JSON %s: %s", json_path, exc)
    return annotations


def prepare_dataset(
    raw_root: str | Path,
    output_root: str | Path,
    classes_config_path: str | Path = "configs/classes.yaml",
    augment: bool = True,
    seed: int = 42,
) -> Path:
    """Normalize, split, and export a dataset in YOLO format."""
    raw_root = Path(raw_root)
    output_root = Path(output_root)
    classes_config = load_yaml(classes_config_path)
    alias_map = build_alias_map(classes_config)
    annotations = discover_annotations(raw_root, alias_map)
    if not annotations:
        raise ValueError(f"No supported annotations found under {raw_root}")

    grouped = group_annotations_by_image(annotations)
    splits = stratified_split(grouped, seed=seed)
    output_root.mkdir(parents=True, exist_ok=True)

    for split_name, image_paths in splits.items():
        for image_path in image_paths:
            image_annotations = grouped[image_path]
            output_image_path = output_root / "images" / split_name / image_path.name
            output_label_path = output_root / "labels" / split_name / f"{image_path.stem}.txt"
            write_yolo_example(image_path, image_annotations, output_image_path, output_label_path)

    dataset_yaml = {
        "path": str(output_root.as_posix()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    yaml_path = output_root / "dataset.yaml"
    write_yaml(yaml_path, dataset_yaml)

    if augment:
        oversample_minority_classes(output_root, seed=seed)

    class_distribution: dict[str, int] = defaultdict(int)
    for annotation in annotations:
        class_distribution[annotation.class_name] += 1
    LOGGER.info("Prepared dataset at %s with class distribution %s", output_root, dict(class_distribution))
    return yaml_path
