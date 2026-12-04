"""Dataset-agnostic COCO helpers (FLIR3 and future paired datasets).

``gfyolo.dv_coco`` is intentionally DroneVehicle-specific (fixed root, five
classes, ``*.jpg`` only). This module generalises the same contract so other
YOLO trees can be exported and evaluated without touching the DV ids:

    image_id = index into sorted(images/<split>/*) of the *IR* modality
    boxes    = original-frame pixel xywh (top-left)

Supported image extensions: jpg, jpeg, png (FLIR3 IR frames are ``.jpeg``).
"""
from __future__ import annotations

from pathlib import Path

import cv2

DEFAULT_GLOBS = ("*.jpg", "*.jpeg", "*.png")


def split_images(root: str | Path, modality: str, split: str,
                 globs: tuple[str, ...] = DEFAULT_GLOBS) -> list[Path]:
    base = Path(root) / modality / "images" / split
    imgs: list[Path] = []
    for g in globs:
        imgs.extend(base.glob(g))
    imgs = sorted(set(imgs), key=lambda p: p.name)
    if not imgs:
        raise FileNotFoundError(f"no images under {base} (globs={globs})")
    return imgs


def make_coco_gt(root: str | Path, classes: list[str], modality: str,
                 split: str, globs: tuple[str, ...] = DEFAULT_GLOBS) -> dict:
    """COCO GT for one modality/split; per-image sizes are supported."""
    root = Path(root)
    imgs = split_images(root, modality, split, globs)
    images: list[dict] = []
    annotations: list[dict] = []
    ann_id = 0
    for i, p in enumerate(imgs):
        h, w = cv2.imread(str(p)).shape[:2]
        images.append({"id": i, "file_name": p.name, "width": w, "height": h})
        lbl = root / modality / "labels" / split / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            c, cx, cy, bw, bh = (float(x) for x in parts[:5])
            bw, bh = bw * w, bh * h
            x, y = cx * w - bw / 2, cy * h - bh / 2
            annotations.append({
                "id": ann_id, "image_id": i, "category_id": int(c) + 1,
                "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2), "iscrowd": 0,
                "segmentation": [],
            })
            ann_id += 1
    categories = [{"id": k + 1, "name": n} for k, n in enumerate(classes)]
    return {"images": images, "annotations": annotations,
            "categories": categories}
