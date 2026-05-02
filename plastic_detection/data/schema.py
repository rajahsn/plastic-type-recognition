"""Dataset annotation schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BoundingBox:
    """Pixel-coordinate bounding box."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def to_yolo(self, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        """Convert xyxy pixel box to normalized YOLO xywh."""
        x_center = ((self.xmin + self.xmax) / 2.0) / image_width
        y_center = ((self.ymin + self.ymax) / 2.0) / image_height
        width = (self.xmax - self.xmin) / image_width
        height = (self.ymax - self.ymin) / image_height
        return x_center, y_center, width, height


@dataclass(frozen=True)
class Annotation:
    """Single object annotation."""

    image_path: Path
    class_name: str
    bbox: BoundingBox
