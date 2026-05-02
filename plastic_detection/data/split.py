"""Dataset splitting utilities."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split

from plastic_detection.data.schema import Annotation


def group_annotations_by_image(annotations: list[Annotation]) -> dict[Path, list[Annotation]]:
    """Group annotations by image path."""
    grouped: dict[Path, list[Annotation]] = defaultdict(list)
    for annotation in annotations:
        grouped[annotation.image_path].append(annotation)
    return dict(grouped)


def primary_label_per_image(grouped: dict[Path, list[Annotation]]) -> list[str]:
    """Return a stratification label for each image."""
    labels = []
    for image_annotations in grouped.values():
        counts = Counter(annotation.class_name for annotation in image_annotations)
        labels.append(counts.most_common(1)[0][0])
    return labels


def stratified_split(
    grouped: dict[Path, list[Annotation]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Split images into train, validation, and test sets."""
    if round(train_ratio + val_ratio + test_ratio, 6) != 1.0:
        raise ValueError("Split ratios must sum to 1.0")

    image_paths = list(grouped.keys())
    labels = primary_label_per_image(grouped)

    stratify = labels if len(set(labels)) > 1 else None
    train_paths, holdout_paths, _, holdout_labels = train_test_split(
        image_paths,
        labels,
        test_size=val_ratio + test_ratio,
        random_state=seed,
        stratify=stratify,
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    holdout_stratify = holdout_labels if len(set(holdout_labels)) > 1 else None
    val_paths, test_paths = train_test_split(
        holdout_paths,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=holdout_stratify,
    )
    return {"train": train_paths, "val": val_paths, "test": test_paths}
