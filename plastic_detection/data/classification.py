"""Dataset helpers for folder-based plastic type classification."""

from __future__ import annotations

import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".jfif", ".png", ".webp"}
SPLIT_ALIASES = {"train": "train", "validation": "val", "val": "val", "test": "test"}


def discover_class_names(data_root: str | Path, split: str = "train") -> list[str]:
    """Return sorted class folder names from a folder dataset split."""
    split_path = Path(data_root) / split
    if not split_path.exists():
        raise FileNotFoundError(f"Missing dataset split: {split_path}")
    class_names = sorted(path.name for path in split_path.iterdir() if path.is_dir())
    if not class_names:
        raise ValueError(f"No class folders found under {split_path}")
    return class_names


def prepare_ultralytics_classification_dataset(
    source_root: str | Path = "data",
    output_root: str | Path = "data/processed/plastic_cls",
    overwrite: bool = False,
) -> Path:
    """Create a YOLO classification folder layout with train/val/test splits.

    The user's dataset uses ``validation`` while Ultralytics classification expects
    ``val``. This helper mirrors image files into a clean processed directory and
    leaves the original dataset untouched.
    """
    source_root = Path(source_root)
    output_root = Path(output_root)
    if overwrite and output_root.exists():
        shutil.rmtree(output_root)

    class_names = discover_class_names(source_root, "train")
    for source_split, target_split in SPLIT_ALIASES.items():
        source_split_path = source_root / source_split
        if not source_split_path.exists():
            continue
        for class_name in class_names:
            source_class_path = source_split_path / class_name
            if not source_class_path.exists():
                continue
            target_class_path = output_root / target_split / class_name
            target_class_path.mkdir(parents=True, exist_ok=True)
            for image_path in source_class_path.iterdir():
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    shutil.copy2(image_path, target_class_path / image_path.name)

    return output_root
