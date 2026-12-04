from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from vision_app.data import (
    DataValidationError,
    assign_group_splits,
    ensure_labels_csv,
)


def _write_sample(dataset: Path, group: str, stem: str, defective: bool) -> None:
    group_dir = dataset / group
    group_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 12), color=(100, 110, 120)).save(group_dir / f"{stem}.jpg")
    mask = Image.new("L", (20, 12), color=0)
    if defective:
        mask.putpixel((3, 4), 1)
    mask.save(group_dir / f"{stem}_label.bmp")


def _make_dataset(root: Path, groups: int = 14) -> tuple[Path, Path]:
    project = root
    dataset = project / "data" / "KolektorSDD"
    for number in range(1, groups + 1):
        group = f"kos{number:02d}"
        _write_sample(dataset, group, "normal", False)
        _write_sample(dataset, group, "defect", True)
    return project, dataset


def test_labels_are_derived_from_exact_mask_pixels(tmp_path: Path) -> None:
    project, dataset = _make_dataset(tmp_path)
    csv_path = project / "labels.csv"

    rows = ensure_labels_csv(csv_path, dataset, project)

    assert len(rows) == 28
    assert sum(row["label"] == 1 for row in rows) == 14
    assert csv_path.is_file()
    with csv_path.open(encoding="utf-8", newline="") as file:
        saved = list(csv.DictReader(file))
    assert {row["label"] for row in saved} == {"0", "1"}
    assert all(row["group"].startswith("kos") for row in saved)


def test_missing_matching_mask_fails_instead_of_skipping(tmp_path: Path) -> None:
    project, dataset = _make_dataset(tmp_path)
    (dataset / "kos01" / "normal_label.bmp").unlink()

    with pytest.raises(DataValidationError, match="마스크"):
        ensure_labels_csv(project / "labels.csv", dataset, project)


def test_existing_labels_csv_must_match_masks(tmp_path: Path) -> None:
    project, dataset = _make_dataset(tmp_path)
    csv_path = project / "labels.csv"
    rows = ensure_labels_csv(csv_path, dataset, project)
    rows[0]["label"] = 1 - rows[0]["label"]
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("image_path", "mask_path", "label", "group"))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(DataValidationError, match="일치하지 않습니다"):
        ensure_labels_csv(csv_path, dataset, project)


def test_group_splits_are_disjoint_and_seed_reproducible(tmp_path: Path) -> None:
    project, dataset = _make_dataset(tmp_path)
    rows = ensure_labels_csv(project / "labels.csv", dataset, project)

    first = assign_group_splits(rows, seed=31)
    second = assign_group_splits(rows, seed=31)

    split_groups = {
        split: {row["group"] for row in first if row["split"] == split}
        for split in ("train", "validation", "test")
    }
    assert not (split_groups["train"] & split_groups["validation"])
    assert not (split_groups["train"] & split_groups["test"])
    assert not (split_groups["validation"] & split_groups["test"])
    assert [(row["image_path"], row["split"]) for row in first] == [
        (row["image_path"], row["split"]) for row in second
    ]
    for split in split_groups:
        assert {row["label"] for row in first if row["split"] == split} == {0, 1}
