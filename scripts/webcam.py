"""Run real-time webcam detection with a trained YOLOv8 model."""

from __future__ import annotations

import argparse

import cv2

from plastic_detection.utils.device import resolve_device
from plastic_detection.utils.yolo import ensure_yolo_config_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    ensure_yolo_config_dir()
    from ultralytics import YOLO

    model = YOLO(args.model)
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    device = resolve_device(args.device)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = model.predict(frame, conf=args.conf, device=device, verbose=False)[0]
        annotated = result.plot()
        cv2.imshow("Plastic Detection", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
