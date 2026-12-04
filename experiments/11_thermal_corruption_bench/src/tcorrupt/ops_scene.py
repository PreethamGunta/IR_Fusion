"""Scene-stage operators: low contrast (S1) and thermal crossover (S2)."""
from __future__ import annotations

import numpy as np


def S1_lowcontrast(gray: np.ndarray, contrast_kept: float,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Compress contrast around the frame mean by ``contrast_kept``."""
    c = float(contrast_kept)
    mean = float(gray.mean())
    return mean + c * (gray - mean)


def S2_crossover(gray: np.ndarray, alpha: float, boxes_xyxy,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Box-aware thermal crossover.

    For every GT body box the local background ``b`` is estimated from a ring
    around the box, the body mean ``mb`` is moved to ``b + alpha*(mb-b)`` and
    the internal texture is retained with factor ``eta = max(alpha, 0.3)`` so
    the body never becomes a perfectly flat patch.  ``alpha = 0`` makes the
    body equal to its background (invisible); negative alpha inverts it.
    """
    if boxes_xyxy is None:
        raise ValueError("S2_crossover is box-aware: boxes_xyxy is required")
    a = float(alpha)
    eta = max(a, 0.3)
    h, w = gray.shape
    out = gray.copy()

    def _clip_box(b):
        x1, y1, x2, y2 = (float(v) for v in b)
        x1 = int(np.floor(max(0.0, min(x1, w - 1))))
        y1 = int(np.floor(max(0.0, min(y1, h - 1))))
        x2 = int(np.ceil(max(0.0, min(x2, w))))
        y2 = int(np.ceil(max(0.0, min(y2, h))))
        return x1, y1, x2, y2

    for b in boxes_xyxy:
        x1, y1, x2, y2 = _clip_box(b)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        inside = np.zeros((h, w), dtype=bool)
        inside[y1:y2, x1:x2] = True
        pad = max(3, int(0.5 * min(x2 - x1, y2 - y1)))
        ex1, ey1 = max(0, x1 - pad), max(0, y1 - pad)
        ex2, ey2 = min(w, x2 + pad), min(h, y2 + pad)
        expanded = np.zeros((h, w), dtype=bool)
        expanded[ey1:ey2, ex1:ex2] = True
        ring = expanded & ~inside
        if int(ring.sum()) < 16:
            ring = ~inside
        if int(ring.sum()) < 16:
            continue
        bg = float(np.median(gray[ring]))
        body = gray[inside]
        mb = float(body.mean())
        target = bg + a * (mb - bg)
        out[inside] = target + eta * (body - mb)
    return out
