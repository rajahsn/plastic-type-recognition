from plastic_detection.recycling import get_recycling_guidance


def test_recycling_guidance_for_pet():
    guidance = get_recycling_guidance("PET")

    assert guidance["code"] == "1"
    assert guidance["level"] == "high"


def test_unknown_recycling_guidance_falls_back_to_other():
    guidance = get_recycling_guidance("unknown")

    assert guidance["code"] == "7"
