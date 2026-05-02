from plastic_detection.modeling.inference import Detection


def test_detection_schema_is_json_ready():
    detection = Detection(class_id=0, class_name="PET", confidence=0.9, bbox_xyxy=[1, 2, 3, 4])

    assert detection.class_name == "PET"
    assert detection.bbox_xyxy == [1, 2, 3, 4]
