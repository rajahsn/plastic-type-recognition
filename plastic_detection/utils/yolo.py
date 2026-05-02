"""Ultralytics integration helpers."""

from __future__ import annotations

import os
from pathlib import Path


def ensure_yolo_config_dir(path: str | Path = ".ultralytics") -> Path:
    """Keep Ultralytics settings inside the project for reproducible, permission-safe runs."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(target.resolve()))
    return target
