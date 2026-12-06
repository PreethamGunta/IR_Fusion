"""Observer-noise fields and their analytic PSD (H2 / X06)."""
from __future__ import annotations

import numpy as np

from . import paths  # noqa: F401  (puts EXP11/src on sys.path)
import tcorrupt as tc

KINDS = ("W", "CS", "RS", "PF", "BB")


def _freqs(shape):
    h, w = shape
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    return np.meshgrid(fx, fy)


def noise_field(kind: str, shape, sigma: float, rng, band: float = 0.25) -> np.ndarray:
    """A zero-mean field with variance approximately ``sigma**2``."""
    h, w = int(shape[0]), int(shape[1])
    s = float(sigma)
    kind = str(kind).upper()
    if s == 0:
        return np.zeros((h, w), dtype=np.float64)
    if kind == "W":
        return rng.normal(0.0, s, size=(h, w))
    if kind == "CS":
        c = rng.normal(0.0, s, size=w)
        return np.broadcast_to(c[None, :], (h, w)).copy()
    if kind == "RS":
        r = rng.normal(0.0, s, size=h)
        return np.broadcast_to(r[:, None], (h, w)).copy()
    if kind in ("PF", "BB"):
        white = rng.normal(0.0, 1.0, size=(h, w))
        F = np.fft.fft2(white)
        fxg, fyg = _freqs((h, w))
        rad = np.sqrt(fxg ** 2 + fyg ** 2)
        if kind == "PF":
            amp = np.zeros_like(rad)
            nz = rad > 0
            amp[nz] = 1.0 / rad[nz]
        else:
            lo = max(band / np.sqrt(2.0), 1e-6)
            hi = band * np.sqrt(2.0)
            amp = ((rad >= lo) & (rad <= hi)).astype(np.float64)
            if not amp.any():
                amp = (rad > 0).astype(np.float64)
        amp[0, 0] = 0.0
        field = np.fft.ifft2(F * amp).real
        sd = float(np.std(field))
        if sd > 0:
            field *= s / sd
        return field
    raise ValueError(f"unknown observer-noise kind {kind!r}")


def add_noise(img_u8, kind: str, sigma: float, seed) -> np.ndarray:
    img = np.asarray(img_u8)
    if float(sigma) == 0:
        return img.astype(np.uint8, copy=True)
    if img.ndim == 3:
        shape = img.shape[:2]
    else:
        shape = img.shape
    rng = np.random.default_rng(
        tc.seed_for(tc.PARAMS_BASE, "x06noise", kind, f"{float(sigma):g}", int(seed)))
    field = noise_field(kind, shape, float(sigma), rng)
    out = img.astype(np.float64) + field
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def noise_psd(kind: str, L: int, sigma: float, band: float = 0.25) -> np.ndarray:
    """Analytic PSD using the same normalisation as ``periodogram``."""
    L = int(L)
    s2 = float(sigma) ** 2
    fx = np.fft.fftfreq(L)
    fy = np.fft.fftfreq(L)
    fxg, fyg = np.meshgrid(fx, fy)
    rad = np.sqrt(fxg ** 2 + fyg ** 2)
    kind = str(kind).upper()
    N = np.zeros((L, L), dtype=np.float64)
    if s2 == 0:
        return N
    if kind == "W":
        N[:] = s2
    elif kind == "CS":
        N[0, :] = s2 * L
    elif kind == "RS":
        N[:, 0] = s2 * L
    elif kind == "PF":
        nz = rad > 0
        N[nz] = 1.0 / rad[nz] ** 2
        tot = float(np.sum(N))
        if tot > 0:
            N *= s2 * L * L / tot
    elif kind == "BB":
        lo = max(band / np.sqrt(2.0), 1e-6)
        hi = band * np.sqrt(2.0)
        m = (rad >= lo) & (rad <= hi)
        if not m.any():
            m = rad > 0
        N[m] = 1.0
        tot = float(np.sum(N))
        if tot > 0:
            N *= s2 * L * L / tot
    else:
        raise ValueError(f"unknown observer-noise kind {kind!r}")
    N[0, 0] = 0.0
    return N
