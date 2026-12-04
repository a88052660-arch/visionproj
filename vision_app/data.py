from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "KolektorSDD"
LABELS_CSV = ROOT_DIR / "labels.csv"
SPLITS_CSV = ROOT_DIR / "artifacts" / "splits.csv"
SPLIT_SUMMARY_JSON = ROOT_DIR / "artifacts" / "split_summary.json"
LABEL_COLUMNS = ("image_path", "mask_path", "label", "group")
SPLIT_COLUMNS = (*LABEL_COLUMNS, "split")
GROUP_PATTERN = re.compile(r"kos\d{2}", re.IGNORECASE)


class DataValidationError(ValueError):
    """Raised when image, mask, or label metadata is inconsistent."""


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise DataValidationError(f"데이터 경로가 프로젝트 폴더 밖에 있습니다: {path}") from exc


def derive_label_rows(
    data_root: Path = DATA_DIR,
    project_root: Path = ROOT_DIR,
) -> list[dict[str, Any]]:
    data_root = data_root.resolve()
    project_root = project_root.resolve()
    if not data_root.is_dir():
        raise DataValidationError(f"데이터 폴더를 찾을 수 없습니다: {data_root}")

    group_dirs = sorted(path for path in data_root.iterdir() if path.is_dir())
    if not group_dirs:
        raise DataValidationError(f"kosXX 그룹 폴더가 없습니다: {data_root}")

    rows: list[dict[str, Any]] = []
    seen_images: set[str] = set()
    for group_dir in group_dirs:
        if GROUP_PATTERN.fullmatch(group_dir.name) is None:
            raise DataValidationError(f"지원하지 않는 그룹 폴더 이름입니다: {group_dir.name}")

        files = [path for path in group_dir.iterdir() if path.is_file()]
        jpgs = sorted(path for path in files if path.suffix.casefold() == ".jpg")
        masks = sorted(path for path in files if path.suffix.casefold() == ".bmp")
        by_name = {path.name.casefold(): path for path in masks}
        if len(by_name) != len(masks):
            raise DataValidationError(f"마스크 파일명이 중복됩니다: {group_dir.name}")

        expected_masks = {
            f"{image_path.stem}_label.bmp".casefold()
            for image_path in jpgs
        }
        extra_masks = set(by_name) - expected_masks
        if extra_masks:
            raise DataValidationError(
                f"짝이 없는 BMP 마스크가 있습니다: {group_dir.name}/{sorted(extra_masks)[0]}"
            )

        for image_path in jpgs:
            image_key = image_path.relative_to(data_root).as_posix().casefold()
            if image_key in seen_images:
                raise DataValidationError(f"이미지 경로가 중복됩니다: {image_path}")
            seen_images.add(image_key)
            mask_key = f"{image_path.stem}_label.bmp".casefold()
            mask_path = by_name.get(mask_key)
            if mask_path is None:
                raise DataValidationError(
                    f"같은 stem의 정답 마스크가 없습니다: {image_path.name}"
                )

            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image, Image.open(mask_path) as mask:
                    if image.size != mask.size:
                        raise DataValidationError(
                            f"이미지와 마스크 크기가 다릅니다: {image_path.name}"
                        )
                    label = int(mask.convert("L").getbbox() is not None)
            except DataValidationError:
                raise
            except OSError as exc:
                raise DataValidationError(
                    f"이미지 또는 마스크를 읽을 수 없습니다: {image_path.name}"
                ) from exc

            rows.append(
                {
                    "image_path": _relative_path(image_path, project_root),
                    "mask_path": _relative_path(mask_path, project_root),
                    "label": label,
                    "group": group_dir.name,
                }
            )

    if not rows:
        raise DataValidationError(f"JPG 이미지가 없습니다: {data_root}")
    return sorted(rows, key=lambda row: (row["group"], row["image_path"]))


def _read_csv(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or not set(columns).issubset(reader.fieldnames):
            raise DataValidationError(
                f"{path.name}에 필요한 열이 없습니다: {', '.join(columns)}"
            )
        return [{column: row[column] for column in columns} for row in reader]


def ensure_labels_csv(
    labels_path: Path = LABELS_CSV,
    data_root: Path = DATA_DIR,
    project_root: Path = ROOT_DIR,
) -> list[dict[str, Any]]:
    derived = derive_label_rows(data_root, project_root)
    if labels_path.exists():
        existing = _read_csv(labels_path, LABEL_COLUMNS)
        normalized: dict[str, dict[str, Any]] = {}
        for row in existing:
            try:
                label = int(row["label"])
            except ValueError as exc:
                raise DataValidationError("labels.csv의 label은 0 또는 1이어야 합니다.") from exc
            if label not in (0, 1):
                raise DataValidationError("labels.csv의 label은 0 또는 1이어야 합니다.")
            image_path = row["image_path"].strip().replace("\\", "/")
            if image_path in normalized:
                raise DataValidationError(f"labels.csv 이미지 경로가 중복됩니다: {image_path}")
            normalized[image_path] = {
                "image_path": image_path,
                "mask_path": row["mask_path"].strip().replace("\\", "/"),
                "label": label,
                "group": row["group"].strip(),
            }
        expected = {row["image_path"]: row for row in derived}
        if normalized != expected:
            raise DataValidationError(
                "기존 labels.csv가 이미지·마스크 매칭 또는 마스크 라벨과 일치하지 않습니다."
            )
        return derived

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with labels_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(derived)
    return derived


def assign_group_splits(
    rows: list[dict[str, Any]],
    seed: int = 42,
) -> list[dict[str, Any]]:
    if not rows:
        raise DataValidationError("분할할 라벨 데이터가 없습니다.")
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    groups = np.asarray([str(row["group"]) for row in rows], dtype=str)
    if set(np.unique(labels)) != {0, 1}:
        raise DataValidationError("정상과 불량 두 클래스가 모두 있어야 분할할 수 있습니다.")
    if len(np.unique(groups)) < 7:
        raise DataValidationError("그룹 단위 70/15/15 분할에는 최소 7개 그룹이 필요합니다.")

    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    fold_by_row = np.full(len(rows), -1, dtype=np.int64)
    for fold, (_, held_out_indices) in enumerate(
        splitter.split(np.zeros((len(rows), 1)), labels, groups)
    ):
        fold_by_row[held_out_indices] = fold

    group_folds: dict[str, set[int]] = {}
    for group, fold in zip(groups, fold_by_row, strict=True):
        group_folds.setdefault(str(group), set()).add(int(fold))
    if any(len(folds) != 1 for folds in group_folds.values()):
        raise DataValidationError("분할 중 그룹 누수가 발견되었습니다.")

    # Two distinct held-out folds give approximately 14% each; all remaining
    # groups are reserved for training.
    assignments: list[dict[str, Any]] = []
    for row, fold in zip(rows, fold_by_row, strict=True):
        if fold == 0:
            split = "test"
        elif fold == 1:
            split = "validation"
        else:
            split = "train"
        assignments.append({**row, "split": split})

    validate_splits(assignments)
    return assignments


def validate_splits(rows: list[dict[str, Any]]) -> None:
    group_splits: dict[str, set[str]] = {}
    class_counts: dict[str, set[int]] = {}
    for row in rows:
        split = str(row["split"])
        if split not in {"train", "validation", "test"}:
            raise DataValidationError(f"알 수 없는 split입니다: {split}")
        group_splits.setdefault(str(row["group"]), set()).add(split)
        class_counts.setdefault(split, set()).add(int(row["label"]))

    if any(len(splits) != 1 for splits in group_splits.values()):
        raise DataValidationError("같은 kosXX 그룹이 여러 split에 포함되어 있습니다.")
    if set(class_counts) != {"train", "validation", "test"}:
        raise DataValidationError("train/validation/test가 모두 필요합니다.")
    if any(classes != {0, 1} for classes in class_counts.values()):
        raise DataValidationError("각 split에는 정상과 불량 클래스가 모두 있어야 합니다.")


def write_splits(
    rows: list[dict[str, Any]],
    splits_path: Path = SPLITS_CSV,
    summary_path: Path = SPLIT_SUMMARY_JSON,
    seed: int = 42,
) -> list[dict[str, Any]]:
    assignments = assign_group_splits(rows, seed=seed)
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SPLIT_COLUMNS)
        writer.writeheader()
        writer.writerows(assignments)

    summary: dict[str, Any] = {"seed": seed, "splits": {}}
    for split in ("train", "validation", "test"):
        subset = [row for row in assignments if row["split"] == split]
        summary["splits"][split] = {
            "images": len(subset),
            "groups": sorted({row["group"] for row in subset}),
            "class_counts": dict(
                sorted(Counter(str(row["label"]) for row in subset).items())
            ),
        }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return assignments


def read_splits(path: Path = SPLITS_CSV) -> list[dict[str, Any]]:
    if not path.is_file():
        raise DataValidationError(f"분할 목록이 없습니다. 먼저 학습을 실행하세요: {path}")
    rows: list[dict[str, Any]] = []
    for row in _read_csv(path, SPLIT_COLUMNS):
        try:
            label = int(row["label"])
        except ValueError as exc:
            raise DataValidationError("splits.csv의 label은 0 또는 1이어야 합니다.") from exc
        if label not in (0, 1):
            raise DataValidationError("splits.csv의 label은 0 또는 1이어야 합니다.")
        rows.append({**row, "label": label})
    validate_splits(rows)
    return rows
