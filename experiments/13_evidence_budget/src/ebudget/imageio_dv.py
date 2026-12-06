"""DV image loading and corruption that is bit-identical to eval_corrupt."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import paths

import tcorrupt as tc  # noqa: E402  (paths inserted EXP11/src)


def list_images(split: str) -> list[Path]:
    root = paths.dv_root() / "ir" / "images" / split
    return sorted(root.glob("*.jpg"))


def load_gt_boxes(split: str) -> dict[int, list[tuple[int, int, float, float, float, float]]]:
    gt = json.loads(paths.gt_path(split).read_text())
    out: dict[int, list[tuple[int, int, float, float, float, float]]] = {}
    for a in gt["annotations"]:
        x, y, w, h = (float(v) for v in a["bbox"])
        out.setdefault(int(a["image_id"]), []).append(
            (int(a["id"]), int(a["category_id"]), x, y, x + w, y + h))
    return out


def corrupt_like_eval(path, idx: int, cond: str, boxes_xyxy=None) -> np.ndarray:
    """Reproduce ``tbench.eval_corrupt._work`` for one image/condition."""
    path = Path(path)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    return corrupt_array_like_eval(img, path.stem, cond, boxes_xyxy)


def corrupt_array_like_eval(img, stem: str, cond: str, boxes_xyxy=None) -> np.ndarray:
    from tbench.eval_corrupt import _seed_for_cond

    if cond == "clean":
        return np.array(img, copy=True)
    spec = tc.eval_spec(str(stem), cond)
    boxes = boxes_xyxy if any(f in tc.BOX_AWARE for f, _ in spec) else None
    out = tc.apply_chain(np.asarray(img), spec, _seed_for_cond(cond, str(stem)),
                         boxes_xyxy=boxes)
    if out.ndim == 3:
        out = out[..., 0]
    return out
