"""Train a configured YOLOv8 experiment."""

from __future__ import annotations

import argparse

from plastic_detection.modeling.train import train_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_baseline.yaml")
    args = parser.parse_args()
    result = train_from_config(args.config)
    print(result)


if __name__ == "__main__":
    main()
