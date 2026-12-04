from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import csv
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from vision_app.data import (
    DATA_DIR,
    LABELS_CSV,
    ROOT_DIR,
    SPLITS_CSV,
    SPLIT_SUMMARY_JSON,
    ensure_labels_csv,
    read_splits,
    write_splits,
)
from vision_app.features import extract_features, preprocessing_spec


MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "model.joblib"
PREPROCESSING_PATH = MODEL_DIR / "preprocessing.json"
SAMPLE_MANIFEST_PATH = MODEL_DIR / "sample_manifest.json"
PREPROCESSING_CODE_PATH = MODEL_DIR / "feature_extraction.py"
SAMPLE_DIR = ROOT_DIR / "web" / "samples"
EVALUATION_PATH = ROOT_DIR / "artifacts" / "evaluation.json"
EVALUATION_MARKDOWN_PATH = ROOT_DIR / "artifacts" / "evaluation.md"
ERROR_CASES_PATH = ROOT_DIR / "artifacts" / "error_cases.csv"
FEATURE_CODE_PATH = ROOT_DIR / "vision_app" / "features.py"
DEFAULT_SEED = 42
SAMPLES_PER_CLASS = 3


def choose_threshold(y_true: np.ndarray, positive_scores: np.ndarray) -> float:
    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("validation에는 정상·불량 클래스가 모두 있어야 합니다.")
    if len(y_true) != len(positive_scores) or len(y_true) == 0:
        raise ValueError("validation 정답과 점수 길이가 비어 있거나 일치하지 않습니다.")
    if not np.isfinite(positive_scores).all():
        raise ValueError("validation 점수에 유효하지 않은 값이 있습니다.")

    candidates = np.unique(np.concatenate(([0.0, 1.0], positive_scores)))
    scored: list[tuple[float, float, float]] = []
    for threshold in candidates:
        predicted = (positive_scores >= threshold).astype(np.int64)
        f1 = f1_score(y_true, predicted, pos_label=1, zero_division=0)
        recall = recall_score(y_true, predicted, pos_label=1, zero_division=0)
        scored.append((float(f1), float(recall), float(threshold)))
    return max(scored, key=lambda item: (item[0], item[1], item[2]))[2]


def evaluate_predictions(
    y_true: np.ndarray,
    positive_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("test에는 정상·불량 클래스가 모두 있어야 합니다.")
    if len(y_true) != len(positive_scores):
        raise ValueError("test 정답과 점수의 길이가 일치하지 않습니다.")
    predicted = (positive_scores >= threshold).astype(np.int64)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "defect_precision": float(
            precision_score(y_true, predicted, pos_label=1, zero_division=0)
        ),
        "defect_recall": float(
            recall_score(y_true, predicted, pos_label=1, zero_division=0)
        ),
        "defect_f1": float(f1_score(y_true, predicted, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "labels": ["normal(0)", "defect(1)"],
            "rows_actual_columns_predicted": matrix.tolist(),
        },
        "threshold": float(threshold),
        "test_images": int(len(y_true)),
    }


def fit_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        ),
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def _feature_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.stack(
        [
            extract_features(ROOT_DIR / str(row["image_path"]))
            for row in rows
        ]
    )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _make_samples(test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for label, name in ((0, "normal"), (1, "defect")):
        candidates = sorted(
            (row for row in test_rows if int(row["label"]) == label),
            key=lambda row: (str(row["group"]), str(row["image_path"])),
        )
        if not candidates:
            raise ValueError(f"시험 샘플을 만들 {name} 이미지가 없습니다.")
        for number, row in enumerate(candidates[:SAMPLES_PER_CLASS], start=1):
            filename = f"{name}_{number:02d}.jpg"
            source = ROOT_DIR / str(row["image_path"])
            shutil.copyfile(source, SAMPLE_DIR / filename)
            manifest.append(
                {
                    "id": f"{name}-{number:02d}",
                    "reference_label": label,
                    "image": f"/api/samples/{name}-{number:02d}/image",
                }
            )
    _write_json(SAMPLE_MANIFEST_PATH, manifest)
    return manifest


def _write_error_cases(
    test_rows: list[dict[str, Any]],
    test_scores: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    columns = (
        "image_path",
        "group",
        "true_label",
        "predicted_label",
        "model_score_0_to_1",
        "threshold_0_to_1",
        "error_type",
    )
    errors: list[dict[str, Any]] = []
    for row, score in zip(test_rows, test_scores, strict=True):
        actual = int(row["label"])
        predicted = int(score >= threshold)
        if actual == predicted:
            continue
        errors.append(
            {
                "image_path": row["image_path"],
                "group": row["group"],
                "true_label": actual,
                "predicted_label": predicted,
                "model_score_0_to_1": f"{float(score):.8f}",
                "threshold_0_to_1": f"{threshold:.8f}",
                "error_type": "false_positive" if predicted == 1 else "false_negative",
            }
        )
    ERROR_CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ERROR_CASES_PATH.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(errors)
    return errors


def _write_evaluation_markdown(
    metrics: dict[str, Any],
    split_summary: dict[str, Any],
    class_counts: dict[str, int],
    errors: list[dict[str, Any]],
) -> None:
    matrix = metrics["confusion_matrix"]["rows_actual_columns_predicted"]
    lines = [
        "# 최종 test 평가",
        "",
        "> KolektorSDD 기반 교육용 분류 결과이며 실제 제품 품질을 보증하지 않습니다.",
        "",
        f"- Test 이미지 수: {metrics['test_images']}",
        f"- Accuracy: {metrics['accuracy']:.4f}",
        f"- 불량 precision: {metrics['defect_precision']:.4f}",
        f"- 불량 recall: {metrics['defect_recall']:.4f}",
        f"- Threshold (validation에서 선택): {metrics['threshold']:.6f}",
        f"- 오분류 수: {len(errors)} (false positive {sum(e['error_type'] == 'false_positive' for e in errors)}, false negative {sum(e['error_type'] == 'false_negative' for e in errors)})",
        "- 혼동행렬 (행=실제, 열=예측; 정상, 불량 순):",
        f"  - 정상: {matrix[0]}",
        f"  - 불량: {matrix[1]}",
        "",
        "## 전체 라벨 분포",
        "",
        f"- 정상: {class_counts.get('0', 0)}",
        f"- 불량: {class_counts.get('1', 0)}",
        "",
        "## 그룹 분할",
        "",
    ]
    for split, detail in split_summary["splits"].items():
        lines.append(
            f"- {split}: {detail['images']}장, {len(detail['groups'])}개 그룹"
        )
    lines.extend(["", "## 오분류 사례", ""])
    if errors:
        for error in errors:
            lines.append(
                f"- {error['error_type']}: `{error['image_path']}` "
                f"(그룹 {error['group']}, 실제 {error['true_label']}, "
                f"예측 {error['predicted_label']}, 모델 점수 "
                f"{float(error['model_score_0_to_1']):.4f})"
            )
    else:
        lines.append("오분류 없음. 상세 목록은 `error_cases.csv`의 헤더만 포함합니다.")
    EVALUATION_MARKDOWN_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_MARKDOWN_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    labels = ensure_labels_csv(LABELS_CSV, DATA_DIR, ROOT_DIR)
    class_counts = dict(sorted(Counter(str(row["label"]) for row in labels).items()))
    groups = sorted({str(row["group"]) for row in labels})
    print(
        f"데이터 확인: {len(labels)}장, {len(groups)}개 그룹; "
        f"정상 {class_counts.get('0', 0)}, 불량 {class_counts.get('1', 0)}"
    )
    split_rows = write_splits(labels, SPLITS_CSV, SPLIT_SUMMARY_JSON, seed)
    split_rows = read_splits(SPLITS_CSV)
    split_summary = json.loads(SPLIT_SUMMARY_JSON.read_text(encoding="utf-8"))
    split_groups = {
        name: {row["group"] for row in split_rows if row["split"] == name}
        for name in ("train", "validation", "test")
    }
    if (
        split_groups["train"] & split_groups["validation"]
        or split_groups["train"] & split_groups["test"]
        or split_groups["validation"] & split_groups["test"]
    ):
        raise RuntimeError("train/validation/test 간 그룹 중복이 발견되었습니다.")
    print("그룹 검증 완료: train/validation/test 교집합 0")
    split_records = {
        name: [row for row in split_rows if row["split"] == name]
        for name in ("train", "validation", "test")
    }
    train_rows = split_records["train"]
    validation_rows = split_records["validation"]
    test_rows = split_records["test"]

    print("CPU LogisticRegression 학습을 시작합니다.")
    X_train = _feature_matrix(train_rows)
    y_train = np.asarray([int(row["label"]) for row in train_rows], dtype=np.int64)
    pipeline = fit_classifier(X_train, y_train, seed)

    positive_class_index = int(np.flatnonzero(pipeline.classes_ == 1)[0])
    X_validation = _feature_matrix(validation_rows)
    y_validation = np.asarray(
        [int(row["label"]) for row in validation_rows],
        dtype=np.int64,
    )
    validation_scores = pipeline.predict_proba(X_validation)[:, positive_class_index]
    threshold = choose_threshold(y_validation, validation_scores)

    # Test data is first transformed and evaluated only after the pipeline and
    # validation threshold have been fixed.
    X_test = _feature_matrix(test_rows)
    y_test = np.asarray([int(row["label"]) for row in test_rows], dtype=np.int64)
    test_scores = pipeline.predict_proba(X_test)[:, positive_class_index]
    metrics = evaluate_predictions(y_test, test_scores, threshold)
    errors = _write_error_cases(test_rows, test_scores, threshold)

    spec = preprocessing_spec()
    spec["feature_length"] = int(X_train.shape[1])
    feature_code = FEATURE_CODE_PATH.read_bytes()
    feature_code_hash = hashlib.sha256(feature_code).hexdigest()
    spec["feature_code_sha256"] = feature_code_hash
    bundle = {
        "model": pipeline,
        "threshold": threshold,
        "positive_class": 1,
        "preprocessing": spec,
        "seed": seed,
        "feature_code_sha256": feature_code_hash,
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    _write_json(PREPROCESSING_PATH, spec)
    PREPROCESSING_CODE_PATH.write_bytes(feature_code)
    samples = _make_samples(test_rows)

    evaluation = {
        "metrics": metrics,
        "threshold_selection": {
            "split": "validation",
            "criterion": "maximum defect F1; ties prefer higher recall, then higher threshold",
        },
        "seed": seed,
        "class_counts": class_counts,
        "split_summary": split_summary,
        "model_file": MODEL_PATH.relative_to(ROOT_DIR).as_posix(),
        "preprocessing_file": PREPROCESSING_PATH.relative_to(ROOT_DIR).as_posix(),
        "preprocessing_code_file": PREPROCESSING_CODE_PATH.relative_to(ROOT_DIR).as_posix(),
        "sample_count": len(samples),
        "error_case_count": len(errors),
        "error_cases_file": ERROR_CASES_PATH.relative_to(ROOT_DIR).as_posix(),
    }
    _write_json(EVALUATION_PATH, evaluation)
    _write_evaluation_markdown(evaluation["metrics"], split_summary, class_counts, errors)

    print(f"라벨: {len(labels)}장; 정상 {class_counts.get('0', 0)}, 불량 {class_counts.get('1', 0)}")
    for split, detail in split_summary["splits"].items():
        print(
            f"{split}: {detail['images']}장, {len(detail['groups'])}개 그룹, "
            f"클래스 {detail['class_counts']}"
        )
    print(f"최종 test 지표: {json.dumps(metrics, ensure_ascii=False)}")
    print(f"오분류 사례: {len(errors)}건 ({ERROR_CASES_PATH})")
    print(f"모델 저장: {MODEL_PATH}")
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="KolektorSDD 교육용 분류 모델 학습")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    train(seed=args.seed)


if __name__ == "__main__":
    main()
