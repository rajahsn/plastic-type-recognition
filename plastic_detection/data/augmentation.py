"""Albumentations-based augmentation for YOLO datasets."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from tqdm import tqdm


def build_training_augmenter() -> A.Compose:
    """Create a conservative object-detection augmentation pipeline."""
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.35),
            A.HueSaturationValue(p=0.25),
            A.ShiftScaleRotate(shift_limit=0.04, scale_limit=0.12, rotate_limit=12, border_mode=cv2.BORDER_CONSTANT, p=0.45),
            A.GaussNoise(p=0.15),
            A.MotionBlur(blur_limit=3, p=0.1),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.25),
    )


def read_yolo_label(path: Path) -> tuple[list[list[float]], list[int]]:
    """Read YOLO labels from a text file."""
    boxes: list[list[float]] = []
    labels: list[int] = []
    if not path.exists():
        return boxes, labels
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        labels.append(int(parts[0]))
        boxes.append([float(value) for value in parts[1:]])
    return boxes, labels


def write_yolo_label(path: Path, boxes: list[list[float]], labels: list[int]) -> None:
    """Write YOLO labels to disk."""
    lines = []
    for label, box in zip(labels, boxes):
        lines.append(f"{label} " + " ".join(f"{value:.6f}" for value in box))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def oversample_minority_classes(dataset_root: str | Path, target_per_class: int | None = None, seed: int = 42) -> None:
    """Augment train images until each class reaches target count."""
    rng = np.random.default_rng(seed)
    root = Path(dataset_root)
    image_dir = root / "images" / "train"
    label_dir = root / "labels" / "train"
    augmenter = build_training_augmenter()

    image_paths = sorted([*image_dir.glob("*.jpg"), *image_dir.glob("*.jpeg"), *image_dir.glob("*.png")])
    label_lookup = {path: label_dir / f"{path.stem}.txt" for path in image_paths}
    class_counts: Counter[int] = Counter()
    image_classes: dict[Path, set[int]] = {}

    for image_path, label_path in label_lookup.items():
        _, labels = read_yolo_label(label_path)
        image_classes[image_path] = set(labels)
        class_counts.update(labels)

    if not class_counts:
        return
    target = target_per_class or max(class_counts.values())
    candidates_by_class = {
        class_id: [path for path, labels in image_classes.items() if class_id in labels]
        for class_id in class_counts
    }

    for class_id, count in tqdm(class_counts.items(), desc="Oversampling classes"):
        needed = max(target - count, 0)
        if needed == 0 or not candidates_by_class[class_id]:
            continue
        for index in range(needed):
            source = Path(rng.choice(candidates_by_class[class_id]))
            image = cv2.imread(str(source))
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            boxes, labels = read_yolo_label(label_lookup[source])
            transformed = augmenter(image=image, bboxes=boxes, class_labels=labels)
            output_stem = f"{source.stem}_aug_{class_id}_{index:04d}"
            output_image = image_dir / f"{output_stem}.jpg"
            output_label = label_dir / f"{output_stem}.txt"
            cv2.imwrite(str(output_image), cv2.cvtColor(transformed["image"], cv2.COLOR_RGB2BGR))
            write_yolo_label(output_label, transformed["bboxes"], transformed["class_labels"])
