"""2AFC probe helpers: object selection, erasure, object scoring."""
from __future__ import annotations

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

from . import dprime


def _xyxy(b):
    if isinstance(b, dict):
        return (float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]))
    if len(b) == 6:
        return tuple(float(v) for v in b[2:6])
    return tuple(float(v) for v in b[:4])


def _intersect(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def select_objects(gt_boxes, rng, max_obj=8, size_range=(8, 128), gap=4):
    """Non-overlapping objects after a ``gap``-pixel dilation, random order."""
    cand = []
    for b in gt_boxes:
        x1, y1, x2, y2 = _xyxy(b)
        w, h = x2 - x1, y2 - y1
        if min(w, h) < size_range[0] and max(w, h) < size_range[0]:
            continue
        size = float(np.sqrt(max(w * h, 1e-9)))
        if size < size_range[0] or size > size_range[1]:
            continue
        cand.append((b, (x1, y1, x2, y2)))
    order = rng.permutation(len(cand))
    chosen = []
    chosen_boxes = []
    for i in order:
        b, box = cand[int(i)]
        d = (box[0] - gap, box[1] - gap, box[2] + gap, box[3] + gap)
        if any(_intersect(d, _xyxy(c)) for c in chosen_boxes):
            continue
        chosen.append(b)
        chosen_boxes.append(box)
        if len(chosen) >= int(max_obj):
            break
    return chosen


def _ring_sigma(img, box, all_boxes):
    x1, y1, x2, y2 = _xyxy(box)
    L = dprime.window_side(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    sx, sy = dprime._start(cx, L), dprime._start(cy, L)
    win = dprime.extract_window(img, cx, cy, L)
    bw = dprime._win_box(_xyxy(box), sx, sy, L)
    ow = [dprime._win_box(_xyxy(b), sx, sy, L) for b in all_boxes
          if _xyxy(b) != _xyxy(box)]
    ring = dprime.ring_mask(L, bw, ow)
    _, sig = dprime.ring_background(win, ring)
    return float(sig)


def erase(img_u8, boxes, seed) -> np.ndarray:
    img = np.asarray(img_u8, dtype=np.uint8)
    if not boxes:
        return img.copy()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for b in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in _xyxy(b))
        mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 255
    if cv2 is None:
        raise RuntimeError("cv2 required for erase")
    k = np.ones((7, 7), np.uint8)
    dmask = cv2.dilate(mask, k)
    bg = cv2.inpaint(img, dmask, 3, cv2.INPAINT_TELEA)
    out = img.astype(np.float64).copy()
    out[dmask == 0] = img[dmask == 0]
    rng = np.random.default_rng(int(seed))
    for b in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in _xyxy(b))
        sig = _ring_sigma(img, b, boxes)
        reg = np.zeros((h, w), bool)
        reg[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = True
        reg &= dmask > 0
        if reg.any():
            out[reg] += rng.normal(0.0, sig, size=int(reg.sum()))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def object_score(dets, box) -> float:
    from .outcomes import iou_matrix

    b = np.array(_xyxy(box), dtype=np.float64).reshape(1, 4)
    best = 0.0
    for d in dets:
        xy = np.array([d["bbox"][0], d["bbox"][1],
                       d["bbox"][0] + d["bbox"][2],
                       d["bbox"][1] + d["bbox"][3]], dtype=np.float64)
        iou = float(iou_matrix(b, xy.reshape(1, 4))[0, 0])
        if iou >= 0.5:
            best = max(best, float(d.get("score", 0.0)))
    return best
