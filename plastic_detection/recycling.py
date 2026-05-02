"""Recycling guidance for recognized plastic classes."""

from __future__ import annotations

RECYCLING_GUIDANCE: dict[str, dict[str, str]] = {
    "PET": {
        "code": "1",
        "status": "Widely recyclable",
        "level": "high",
        "note": "Commonly accepted for bottles and food containers. Empty, rinse, and keep caps on if your local program accepts them.",
    },
    "HDPE": {
        "code": "2",
        "status": "Widely recyclable",
        "level": "high",
        "note": "Commonly accepted for milk jugs, detergent bottles, and rigid containers. Empty and rinse before recycling.",
    },
    "PVC": {
        "code": "3",
        "status": "Limited recycling",
        "level": "low",
        "note": "Often not accepted in curbside recycling. Check local drop-off programs for pipes, cards, or vinyl products.",
    },
    "LDPA": {
        "code": "4",
        "status": "Special drop-off",
        "level": "medium",
        "note": "Often treated like LDPE film or bags. Many curbside programs reject it, but store drop-off may accept clean film.",
    },
    "PP": {
        "code": "5",
        "status": "Sometimes recyclable",
        "level": "medium",
        "note": "Accepted by many programs for tubs, lids, and rigid containers, but rules vary by city.",
    },
    "PS": {
        "code": "6",
        "status": "Rarely recyclable",
        "level": "low",
        "note": "Foam and polystyrene are usually not accepted curbside. Look for dedicated foam recycling drop-offs.",
    },
    "Other": {
        "code": "7",
        "status": "Usually not recyclable",
        "level": "low",
        "note": "Mixed or unknown plastics are difficult to recycle. Reuse when possible or check specialized local programs.",
    },
}


def get_recycling_guidance(class_name: str) -> dict[str, str]:
    """Return recycling guidance for a predicted class."""
    return RECYCLING_GUIDANCE.get(class_name, RECYCLING_GUIDANCE["Other"])
