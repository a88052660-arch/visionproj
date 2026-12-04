from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from vision_app import train


def test_sample_manifest_uses_fixed_label_order_and_jpg_only(
    tmp_path: Path,
    monkeypatch,
) -> None:
    project = tmp_path / "project"
    sample_dir = project / "web" / "samples"
    manifest_path = project / "models" / "sample_manifest.json"
    monkeypatch.setattr(train, "ROOT_DIR", project)
    monkeypatch.setattr(train, "SAMPLE_DIR", sample_dir)
    monkeypatch.setattr(train, "SAMPLE_MANIFEST_PATH", manifest_path)

    rows = []
    for label, group, stem in [
        (0, "kos01", "Part0"),
        (0, "kos02", "Part0"),
        (1, "kos03", "Part0"),
        (1, "kos04", "Part0"),
    ]:
        image_path = project / "data" / "KolektorSDD" / group / f"{stem}.jpg"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 12), color=(100, 110, 120)).save(image_path)
        rows.append(
            {
                "image_path": image_path.relative_to(project).as_posix(),
                "group": group,
                "label": label,
                "split": "test",
            }
        )

    manifest = train._make_samples(rows)

    assert [sample["id"] for sample in manifest] == [
        "normal-01",
        "normal-02",
        "defect-01",
        "defect-02",
    ]
    assert all((sample_dir / f"{sample['id'].replace('-', '_')}.jpg").is_file() for sample in manifest)
    assert not list(sample_dir.glob("*.bmp"))
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
