from plastic_detection.modeling.classification import ClassificationPrediction


def test_classification_schema_is_json_ready():
    prediction = ClassificationPrediction(
        class_id=3,
        class_name="PET",
        confidence=0.95,
        top_predictions=[{"class_id": 3, "class_name": "PET", "confidence": 0.95}],
    )

    assert prediction.class_name == "PET"
    assert prediction.top_predictions[0]["confidence"] == 0.95
