"""Optics: defocus (O1), detector inertia (O2), bias field / vignette (O3)."""
from __future__ import annotations

import cv2
import numpy as np

from ._util import disc_kernel, exponential_tail_kernel, filter2d


def O1_defocus(gray: np.ndarray, radius: float, gaussian_sigma: float = 0.5,
               rng: np.random.Generator | None = None) -> np.ndarray:
    """Disc PSF of ``radius`` pixels plus a small Gaussian blur."""
    out = filter2d(gray, disc_kernel(radius))
    if gaussian_sigma and gaussian_sigma > 0:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(gaussian_sigma),
                               sigmaY=float(gaussian_sigma),
                               borderType=cv2.BORDER_REFLECT)
    return out


def O2_inertia(gray: np.ndarray, tail_px: float,
               rng: np.random.Generator | None = None) -> np.ndarray:
    """Causal exponential smear whose direction is drawn from ``rng``."""
    rg = rng if rng is not None else np.random.default_rng(0)
    angle = float(rg.uniform(0.0, 2.0 * np.pi))
    return filter2d(gray, exponential_tail_kernel(tail_px, angle))


def O3_biasfield(gray: np.ndarray, peak_to_peak_dn: float, vignette_beta: float,
                 rng: np.random.Generator | None = None,
                 lens_drops: bool = False) -> np.ndarray:
    """Additive cubic bias field plus radial vignetting.

    The field shape is fixed (no RNG) so the same severity gives the same
    optical signature on every frame; ``lens_drops`` adds a few bright blobs
    for the ``rain`` compound chain.
    """
    h, w = gray.shape
    u = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    v = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    field = (0.60 * u ** 3 + 0.45 * v ** 3
             + 0.30 * u * v ** 2 + 0.25 * u ** 2 * v)
    m = float(np.abs(field).max())
    if m > 0:
        field = field / m
    out = gray + 0.5 * float(peak_to_peak_dn) * field
    vign = 1.0 - float(vignette_beta) * 0.5 * (u * u + v * v)
    out = out * np.clip(vign, 0.25, 1.0)
    if lens_drops:
        rg = rng if rng is not None else np.random.default_rng(0)
        n = int(rg.integers(8, 18))
        for _ in range(n):
            cx, cy = int(rg.integers(0, w)), int(rg.integers(0, h))
            r = int(rg.integers(2, 6))
            cv2.circle(out, (cx, cy), r, 35.0, -1, cv2.LINE_8)
    return out
