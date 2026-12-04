"""Atmosphere: fog / path radiance (A1)."""
from __future__ import annotations

import cv2
import numpy as np


def A1_fog(gray: np.ndarray, tau_a: float, path_radiance: float = 210.0,
           rng: np.random.Generator | None = None,
           rain: bool = False) -> np.ndarray:
    """Uniform transmission at R = 140 m plus additive path radiance.

    ``rain`` adds a deterministic near-vertical streak layer (used only by the
    ``rain`` compound chain; A1 on its own is fog).
    """
    t = float(np.clip(tau_a, 0.0, 1.0))
    out = t * gray + (1.0 - t) * float(path_radiance)
    if rain:
        rg = rng if rng is not None else np.random.default_rng(0)
        h, w = gray.shape
        n = 60
        xs = rg.integers(0, w, size=n)
        ys = rg.integers(0, h, size=n)
        ln = rg.integers(18, 55, size=n)
        strength = int(round(18.0 + 22.0 * (1.0 - t)))
        streak = np.zeros((h, w), dtype=np.uint8)
        for x, y, L in zip(xs, ys, ln):
            cv2.line(streak, (int(x), int(y)), (int(x - 1), int(y + L)),
                     strength, 1, cv2.LINE_8)
        out = out + streak.astype(np.float32)
    return out
