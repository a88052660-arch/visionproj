from __future__ import annotations

import numpy as np
from PIL import Image

from vision_app.features import extract_features
from vision_app.train import choose_threshold, evaluate_predictions, fit_classifier


def test_training_and_inference_use_same_image_feature_function(tmp_path) -> None:
    image_path = tmp_path / "surface.jpg"
    Image.new("RGB", (300, 75), color=(80, 120, 160)).save(image_path)

    from_path = extract_features(image_path)
    from_bytes = extract_features(image_path.read_bytes())

    assert from_path.ndim == 1
    assert from_path.size > 100
    np.testing.assert_array_equal(from_path, from_bytes)


def test_scaler_is_fitted_only_on_training_rows() -> None:
    X_train = np.asarray([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]])
    y_train = np.asarray([0, 1, 0, 1])

    model = fit_classifier(X_train, y_train, seed=9)

    scaler = model.named_steps["standardscaler"]
    assert scaler.n_samples_seen_ == len(X_train)
    assert model.named_steps["logisticregression"].class_weight == "balanced"


def test_threshold_uses_validation_scores_and_metrics_are_computed() -> None:
    validation_labels = np.asarray([0, 0, 1, 1])
    validation_scores = np.asarray([0.1, 0.55, 0.6, 0.85])

    threshold = choose_threshold(validation_labels, validation_scores)
    test_metrics = evaluate_predictions(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.2, 0.7, 0.9, 0.4]),
        threshold=0.6,
    )

    assert threshold == 0.6
    assert test_metrics["accuracy"] == 0.5
    assert test_metrics["defect_precision"] == 0.5
    assert test_metrics["defect_recall"] == 0.5
    assert test_metrics["confusion_matrix"]["rows_actual_columns_predicted"] == [
        [1, 1],
        [1, 1],
    ]
