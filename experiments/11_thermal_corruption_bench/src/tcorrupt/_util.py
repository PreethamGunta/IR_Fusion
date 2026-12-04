"""Small deterministic image helpers shared by the operators.

All helpers are pure functions of their arguments.  No global RNG is used;
callers pass a ``numpy.random.Generator`` when randomness is needed.
"""
from __future__ import annotations

import cv2
import numpy as np

cv2.setNumThreads(1)


def as_gray(img) -> tuple[np.ndarray, str]:
    """View an IR frame as a float32 2-D array.

    ``img`` is uint8 HxW or HxWx3 with the IR value replicated across the
    channels.  Returns (float32 grey, layout) where layout is ``"2d"`` or
    ``"3d"``.
    """
    a = np.asarray(img)
    if a.ndim == 2:
        return a.astype(np.float32, copy=True), "2d"
    if a.ndim == 3 and a.shape[2] == 3:
        return a[..., 0].astype(np.float32, copy=True), "3d"
    raise ValueError(f"expected HxW or HxWx3 uint8, got shape {a.shape}")


def finish(gray: np.ndarray, layout: str) -> np.ndarray:
    """Quantise a float image back to the caller's uint8 layout."""
    u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    if layout == "3d":
        return np.repeat(u8[..., None], 3, axis=2)
    return u8


def agc(gray: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Percentile automatic gain control (re-stretch to the 8-bit range).

    Percentiles are estimated on a deterministic 4x4-strided subsample; on a
    640x512 frame that is ~20k pixels instead of 328k and cuts the measured
    single-core cost from ~8 ms to <1 ms without changing the operator.
    """
    h, w = gray.shape
    sample = gray[::4, ::4] if min(h, w) >= 256 else gray
    p1, p99 = np.percentile(sample, [lo, hi])
    span = float(p99 - p1)
    if not np.isfinite(span) or span < 1e-6:
        return gray
    return (gray - p1) * (255.0 / span)


def gaussian_noise(rng: np.random.Generator, sigma: float,
                   shape: tuple[int, int]) -> np.ndarray:
    return rng.normal(0.0, float(sigma), size=shape).astype(np.float32)


def disc_kernel(radius: float) -> np.ndarray:
    """Normalised disc PSF of the given radius (in pixels)."""
    r = max(float(radius), 1e-3)
    c = int(np.ceil(r))
    yy, xx = np.mgrid[-c:c + 1, -c:c + 1]
    mask = (xx * xx + yy * yy) <= r * r
    k = mask.astype(np.float32)
    s = k.sum()
    if s <= 0:
        k[c, c] = 1.0
        s = 1.0
    return k / s


def exponential_tail_kernel(length: float, angle: float) -> np.ndarray:
    """Causal exponential smear kernel pointing along ``angle`` (radians)."""
    L = max(float(length), 1e-3)
    k = int(np.ceil(L)) * 2 + 1
    centre = k // 2
    kernel = np.zeros((k, k), dtype=np.float32)
    dx, dy = np.cos(angle), np.sin(angle)
    tau = max(L / 2.0, 0.5)
    for t in range(int(np.ceil(L)) + 1):
        x = centre - dx * t
        y = centre - dy * t
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < k and 0 <= iy < k:
            kernel[iy, ix] += float(np.exp(-t / tau))
    s = kernel.sum()
    return kernel / s if s > 0 else np.full((k, k), 1.0 / (k * k), np.float32)


def filter2d(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.filter2D(gray, -1, kernel, borderType=cv2.BORDER_REFLECT)


def clip01(gray: np.ndarray) -> np.ndarray:
    return np.clip(gray, 0.0, 255.0)
