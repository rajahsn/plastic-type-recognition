"""Train plastic type recognition from the folder dataset in data/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plastic_detection.modeling.classification import train_classifier_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_classifier.yaml")
    args = parser.parse_args()
    result = train_classifier_from_config(args.config)
    print(result)


if __name__ == "__main__":
    main()
