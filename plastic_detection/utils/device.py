"""Device selection helpers."""

from __future__ import annotations


def resolve_device(device: str = "auto") -> str:
    """Return a YOLO-compatible device string with CPU/GPU fallback."""
    if device and device != "auto":
        return device
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
