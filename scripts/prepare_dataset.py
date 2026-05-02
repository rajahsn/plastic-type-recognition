"""Prepare raw plastic datasets into YOLO format."""

from __future__ import annotations

import argparse

from plastic_detection.data.prepare import prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", default="data/raw", help="Directory containing raw datasets.")
    parser.add_argument("--output-root", default="data/processed/plastic_yolo", help="YOLO dataset output directory.")
    parser.add_argument("--classes-config", default="configs/classes.yaml", help="Class alias YAML.")
    parser.add_argument("--no-augment", action="store_true", help="Disable minority-class oversampling augmentation.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    yaml_path = prepare_dataset(
        raw_root=args.raw_root,
        output_root=args.output_root,
        classes_config_path=args.classes_config,
        augment=not args.no_augment,
        seed=args.seed,
    )
    print(f"Dataset YAML written to {yaml_path}")


if __name__ == "__main__":
    main()
