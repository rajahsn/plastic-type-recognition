"""Run detector inference for one or more images."""

from __future__ import annotations

import argparse
import json

from plastic_detection.modeling.inference import PlasticDetector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    detector = PlasticDetector(args.model, args.conf, args.device)
    predictions = detector.predict_batch(args.images)
    print(json.dumps([[detection.__dict__ for detection in batch] for batch in predictions], indent=2))


if __name__ == "__main__":
    main()
