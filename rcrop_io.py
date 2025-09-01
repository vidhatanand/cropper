# pylint: disable=c-extension-no-member,no-member,invalid-name,missing-function-docstring,missing-class-docstring
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np  # type: ignore
import cv2  # type: ignore

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def sanitize_name(name: str) -> str:
    out = []
    for ch in name.strip():
        if ch.isalnum() or ch in "_-":
            out.append(ch)
        elif ch.isspace():
            out.append("_")
    return "".join(out) or "unnamed"


def rotate_np(img: np.ndarray, deg: int) -> np.ndarray:
    """Rotate CW by 0/90/180/270 using NumPy (np.rot90 expects CCW)."""
    d = int(deg) % 360
    k_map = {0: 0, 90: 3, 180: 2, 270: 1}
    k = k_map.get(d, 0)
    return np.rot90(img, k) if k else img


def list_images(folder: Path) -> List[Path]:
    return [
        p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def save_image_keep_quality(path: Path, img) -> None:
    """Save with sane quality defaults; preserves 1ch (gray) or 3ch."""
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 100])  # type: ignore[attr-defined]
    elif ext == ".png":
        cv2.imwrite(str(path), img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])  # type: ignore[attr-defined]
    else:
        cv2.imwrite(str(path), img)  # type: ignore[attr-defined]
