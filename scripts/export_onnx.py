"""Export a trained model to ONNX."""

from __future__ import annotations

import argparse

from plastic_detection.modeling.export import export_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    print(export_onnx(args.model, imgsz=args.imgsz))


if __name__ == "__main__":
    main()
