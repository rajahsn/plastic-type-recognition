"""Explainability hooks for future Grad-CAM integration."""

from __future__ import annotations

from pathlib import Path


def write_explainability_placeholder(output_dir: str | Path = "results/explainability") -> Path:
    """Create a placeholder note documenting the explainability extension point."""
    target = Path(output_dir) / "README.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "# Explainability\n\n"
        "Grad-CAM for YOLO can be integrated here using the trained detector backbone layers. "
        "This placeholder keeps the publication pipeline explicit while avoiding unsupported "
        "claims until the target layer is validated for the selected YOLOv8 variant.\n",
        encoding="utf-8",
    )
    return target
