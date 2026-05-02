from pathlib import Path

from plastic_detection.data.converters import build_alias_map, normalize_label
from plastic_detection.data.schema import BoundingBox


def test_label_normalization_aliases():
    alias_map = build_alias_map({"classes": {"PET": {"aliases": ["plastic_bottle"]}}})

    assert normalize_label("plastic-bottle", alias_map) == "PET"
    assert normalize_label("unknown", alias_map) is None


def test_bbox_to_yolo():
    bbox = BoundingBox(xmin=10, ymin=20, xmax=30, ymax=60)

    assert bbox.to_yolo(100, 100) == (0.2, 0.4, 0.2, 0.4)
