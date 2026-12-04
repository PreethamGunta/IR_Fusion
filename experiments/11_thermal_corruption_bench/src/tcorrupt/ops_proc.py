"""Processing: AGC/gamma/hist-equalisation (P1) and hot-source saturation (P2)."""
from __future__ import annotations

import cv2
import numpy as np


def P1_agc(gray: np.ndarray, gamma: float, histeq_blend: float,
           rng: np.random.Generator | None = None) -> np.ndarray:
    """Gamma on a random side, blended with histogram equalisation."""
    rg = rng if rng is not None else np.random.default_rng(0)
    g = float(gamma)
    expo = g if int(rg.integers(0, 2)) == 0 else (1.0 / g)
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    lut = np.clip(255.0 * np.power(np.arange(256, dtype=np.float32) / 255.0, expo),
                  0, 255).astype(np.uint8)
    gamma_img = cv2.LUT(u8, lut).astype(np.float32)
    eq = cv2.equalizeHist(u8).astype(np.float32)
    w = float(np.clip(histeq_blend, 0.0, 1.0))
    return (1.0 - w) * gamma_img + w * eq


def P2_hotsource(gray: np.ndarray, span_left_to_scene: float,
                 grey_levels: int) -> np.ndarray:
    """Clip the top of the range (hot-source saturation) and posterise."""
    x = np.clip(gray, 0.0, 255.0)
    p1, p99 = np.percentile(x, [1.0, 99.0])
    span = float(p99 - p1)
    if span < 1e-6:
        return x
    ceiling = p1 + float(span_left_to_scene) * span
    y = np.minimum(x, ceiling)
    levels = max(int(grey_levels), 2)
    y = np.rint(y / 255.0 * (levels - 1)) * (255.0 / (levels - 1))
    return y
