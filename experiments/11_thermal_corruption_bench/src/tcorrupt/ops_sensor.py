"""Detector: temporal noise, stripes, pixel FPN and defects (D1-D4)."""
from __future__ import annotations

import numpy as np

from ._util import gaussian_noise
from .registry import PARAMS_BASE, seed_for

_D3_CACHE: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}


def D1_netd(gray: np.ndarray, sigma_dn: float,
            rng: np.random.Generator | None = None) -> np.ndarray:
    """Additive temporal (NETD) Gaussian noise."""
    rg = rng if rng is not None else np.random.default_rng(0)
    return gray + gaussian_noise(rg, float(sigma_dn), gray.shape)


def D2_stripes(gray: np.ndarray, column_sigma_dn: float, gain_half_width: float,
               rng: np.random.Generator | None = None,
               row_sigma_fraction: float = 0.30) -> np.ndarray:
    """Column offset + column gain, with a weaker row-offset component."""
    rg = rng if rng is not None else np.random.default_rng(0)
    h, w = gray.shape
    col_off = gaussian_noise(rg, float(column_sigma_dn), (1, w))
    row_off = gaussian_noise(rg, float(column_sigma_dn) * row_sigma_fraction, (h, 1))
    col_gain = 1.0 + rg.uniform(-float(gain_half_width), float(gain_half_width),
                                size=(1, w)).astype(np.float32)
    return (gray + col_off + row_off) * col_gain


def _d3_pattern(h: int, w: int, severity: int, sigma_o: float,
                sigma_g: float) -> tuple[np.ndarray, np.ndarray]:
    key = (h, w, int(severity))
    if key not in _D3_CACHE:
        # One fixed pattern per virtual sensor and severity, NOT per image.
        rg = np.random.default_rng(seed_for(PARAMS_BASE, "D3", int(severity)))
        off = rg.normal(0.0, float(sigma_o), size=(h, w)).astype(np.float32)
        gain = (1.0 + rg.normal(0.0, float(sigma_g),
                                size=(h, w))).astype(np.float32)
        _D3_CACHE[key] = (off, gain)
    return _D3_CACHE[key]


def D3_pixelfpn(gray: np.ndarray, offset_sigma_dn: float, gain_sigma: float,
                severity: int,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Fixed-pattern noise: a stable per-sensor offset/gain map."""
    off, gain = _d3_pattern(gray.shape[0], gray.shape[1], severity,
                            offset_sigma_dn, gain_sigma)
    return gray * gain + off


def D4_defects(gray: np.ndarray, defect_fraction: float, dead_lines: int,
               rng: np.random.Generator | None = None) -> np.ndarray:
    """Random dead pixels plus whole dead rows/columns."""
    rg = rng if rng is not None else np.random.default_rng(0)
    h, w = gray.shape
    out = gray.copy()
    f = float(defect_fraction)
    if f > 0:
        out[rg.random((h, w)) < f] = 0.0
    n = int(dead_lines)
    for _ in range(n):
        if rg.integers(0, 2) == 0:
            out[int(rg.integers(0, h)), :] = 0.0
        else:
            out[:, int(rg.integers(0, w))] = 0.0
    return out
