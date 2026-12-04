from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog
from skimage.transform import resize


TARGET_SIZE = (64, 256)
HOG_ORIENTATIONS = 9
PIXELS_PER_CELL = (8, 8)
CELLS_PER_BLOCK = (2, 2)
BRIGHTNESS_BINS = 16


class ImageInputError(ValueError):
    """Raised when a provided image cannot be transformed consistently."""


def preprocessing_spec() -> dict[str, object]:
    return {
        "version": 1,
        "input": "JPEG/JPG only",
        "color_conversion": "EXIF transpose, then grayscale",
        "resize": {
            "target_height_width": list(TARGET_SIZE),
            "method": "bilinear with anti-aliasing",
            "aspect_ratio": "preserved and centered on a black canvas",
            "range": [0.0, 1.0],
        },
        "hog": {
            "orientations": HOG_ORIENTATIONS,
            "pixels_per_cell": list(PIXELS_PER_CELL),
            "cells_per_block": list(CELLS_PER_BLOCK),
            "block_norm": "L2-Hys",
        },
        "brightness": {
            "statistics": ["mean", "std", "min", "p10", "median", "p90", "max"],
            "histogram_bins": BRIGHTNESS_BINS,
            "histogram_range": [0.0, 1.0],
            "computed_on": "resized image content before padding",
        },
        "feature_length": None,
    }


def _open_grayscale(source: Path | bytes | bytearray | BinaryIO) -> np.ndarray:
    try:
        if isinstance(source, Path):
            image_context = Image.open(source)
        elif isinstance(source, (bytes, bytearray)):
            image_context = Image.open(BytesIO(source))
        else:
            image_context = Image.open(source)
        with image_context as image:
            if image.format != "JPEG":
                raise ImageInputError("JPG/JPEG 형식의 사진만 검사할 수 있습니다.")
            image = ImageOps.exif_transpose(image).convert("L")
            pixels = np.asarray(image, dtype=np.float32) / 255.0
    except ImageInputError:
        raise
    except (OSError, UnidentifiedImageError) as exc:
        raise ImageInputError("사진을 읽을 수 없습니다. 유효한 JPG 파일인지 확인하세요.") from exc
    if pixels.ndim != 2 or pixels.size == 0:
        raise ImageInputError("사진의 픽셀 크기가 올바르지 않습니다.")
    return pixels


def extract_features(source: Path | bytes | bytearray | BinaryIO) -> np.ndarray:
    grayscale = _open_grayscale(source)
    target_height, target_width = TARGET_SIZE
    source_height, source_width = grayscale.shape
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, min(target_width, round(source_width * scale)))
    resized_height = max(1, min(target_height, round(source_height * scale)))
    content = resize(
        grayscale,
        (resized_height, resized_width),
        order=1,
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
    ).astype(np.float32, copy=False)

    canvas = np.zeros(TARGET_SIZE, dtype=np.float32)
    top = (target_height - resized_height) // 2
    left = (target_width - resized_width) // 2
    canvas[top : top + resized_height, left : left + resized_width] = content

    hog_features = hog(
        canvas,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    statistics = np.asarray(
        [
            np.mean(content),
            np.std(content),
            np.min(content),
            *np.quantile(content, [0.1, 0.5, 0.9]).tolist(),
            np.max(content),
        ],
        dtype=np.float32,
    )
    histogram = np.histogram(
        content,
        bins=BRIGHTNESS_BINS,
        range=(0.0, 1.0),
    )[0].astype(np.float32)
    histogram /= max(1, content.size)
    result = np.concatenate((hog_features.astype(np.float32), statistics, histogram))
    if not np.isfinite(result).all():
        raise ImageInputError("사진 특징 계산 결과에 유효하지 않은 값이 있습니다.")
    return result
