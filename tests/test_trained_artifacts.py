from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter

import joblib

from vision_app.data import ROOT_DIR, read_splits, validate_splits


def test_real_training_artifacts_preserve_split_and_feature_integrity() -> None:
    labels_path = ROOT_DIR / "labels.csv"
    split_path = ROOT_DIR / "artifacts" / "splits.csv"
    model_path = ROOT_DIR / "models" / "model.joblib"
    preprocessing_path = ROOT_DIR / "models" / "preprocessing.json"
    preprocessing_code_path = ROOT_DIR / "models" / "feature_extraction.py"

    with labels_path.open(encoding="utf-8", newline="") as file:
        labels = list(csv.DictReader(file))
    splits = read_splits(split_path)
    validate_splits(splits)
    split_sizes = Counter(row["split"] for row in splits)
    training_count = split_sizes["train"]

    bundle = joblib.load(model_path)
    spec = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    feature_code = preprocessing_code_path.read_bytes()
    scaler = bundle["model"].named_steps["standardscaler"]

    assert len(labels) == 399
    assert Counter(row["label"] for row in labels) == {"0": 347, "1": 52}
    assert split_sizes == {"train": 287, "validation": 56, "test": 56}
    assert scaler.n_samples_seen_ == training_count
    assert len(scaler.mean_) == spec["feature_length"]
    assert feature_code == (ROOT_DIR / "vision_app" / "features.py").read_bytes()
    assert hashlib.sha256(feature_code).hexdigest() == spec["feature_code_sha256"]


def test_real_test_metrics_and_misclassified_cases_are_saved() -> None:
    evaluation = json.loads(
        (ROOT_DIR / "artifacts" / "evaluation.json").read_text(encoding="utf-8")
    )
    with (ROOT_DIR / "artifacts" / "error_cases.csv").open(
        encoding="utf-8",
        newline="",
    ) as file:
        errors = list(csv.DictReader(file))
    metrics = evaluation["metrics"]
    confusion = metrics["confusion_matrix"]["rows_actual_columns_predicted"]

    assert set(metrics) >= {
        "accuracy",
        "defect_precision",
        "defect_recall",
        "confusion_matrix",
        "threshold",
    }
    assert sum(sum(row) for row in confusion) == metrics["test_images"]
    assert len(errors) == evaluation["error_case_count"]
    assert all(row["true_label"] != row["predicted_label"] for row in errors)
    assert evaluation["threshold_selection"]["split"] == "validation"


def test_fixed_samples_are_test_images_and_never_include_masks() -> None:
    splits = [
        row for row in read_splits() if row["split"] == "test"
    ]
    manifest = json.loads(
        (ROOT_DIR / "models" / "sample_manifest.json").read_text(encoding="utf-8")
    )
    sample_dir = ROOT_DIR / "web" / "samples"

    assert Counter(sample["reference_label"] for sample in manifest) == {0: 3, 1: 3}
    for label, name in ((0, "normal"), (1, "defect")):
        expected = sorted(
            (row for row in splits if row["label"] == label),
            key=lambda row: (row["group"], row["image_path"]),
        )[:3]
        for number, row in enumerate(expected, start=1):
            sample_path = sample_dir / f"{name}_{number:02d}.jpg"
            original_path = ROOT_DIR / row["image_path"]
            assert sample_path.read_bytes() == original_path.read_bytes()
    assert not list(sample_dir.glob("*.bmp"))
