"""Recognize the plastic type for one or more images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from plastic_detection.modeling.classification import PlasticTypeClassifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="runs/classify/plastic_type_classifier/weights/best.pt")
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    classifier = PlasticTypeClassifier(args.model, device=args.device, top_k=args.top_k)
    predictions = [classifier.predict_json(image)[0] for image in args.images]
    print(json.dumps(predictions, indent=2))


if __name__ == "__main__":
    main()
