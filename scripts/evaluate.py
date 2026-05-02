"""Evaluate a trained YOLOv8 model."""

from __future__ import annotations

import argparse

from plastic_detection.modeling.evaluate import evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to best.pt or last.pt.")
    parser.add_argument("--data", default="data/processed/plastic_yolo/dataset.yaml")
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    metrics = evaluate_model(args.model, args.data, args.output_dir, args.split, args.conf, args.device)
    print(metrics)


if __name__ == "__main__":
    main()
