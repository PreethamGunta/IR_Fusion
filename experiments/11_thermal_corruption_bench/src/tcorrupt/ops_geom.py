"""Geometry: altitude / ground-sample-distance loss (G1)."""
from __future__ import annotations

import cv2
import numpy as np


def G1_altitude(gray: np.ndarray, scale: float,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Area-downsample by ``scale`` then bilinear-upsample to the same size."""
    s = max(float(scale), 1.0)
    h, w = gray.shape
    if s <= 1.0:
        return gray.copy()
    sw, sh = max(1, int(round(w / s))), max(1, int(round(h / s)))
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
