"""D5 erasure helpers (X10): erase a box, EF, controls, transplant fallback."""
from __future__ import annotations

import numpy as np

from . import dprime, twoafc


def erase_boxes(img_u8, boxes, seed) -> np.ndarray:
    """TELEA + texture-noise erase (the pre-registered fill)."""
    return twoafc.erase(img_u8, boxes, seed)


def transplant_fill(img_u8, box, row_span=3, feather=3, seed=0) -> np.ndarray:
    """Same-size background patch transplanted along the row (GT-free, feathered).

    Fallback fill used only when the control-1 threshold is violated.
    """
    img = np.asarray(img_u8).astype(np.float64)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    for dx in range(row_span, row_span + 6):
        px = x2 + dx * bw
        if px + bw <= w:
            out = img.copy()
            out[y1:y2, x1:x2] = img[y1:y2, px:px + bw]
            return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return np.asarray(img_u8).copy()


def ef(present_rate: float, erased_rate: float) -> float:
    """Erasure fraction ``1 - H_erased / H_present``."""
    if present_rate <= 0:
        return float("nan")
    return float(1.0 - erased_rate / present_rate)


def control1_ok(clean_erased_rate: float, threshold: float = 0.02) -> bool:
    """E00 clean H_erased must be < 2%."""
    return clean_erased_rate < threshold
