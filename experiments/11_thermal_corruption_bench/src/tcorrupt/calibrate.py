"""Reference measurements for calibration and realism checks.

``measure(before, after)`` is deliberately modality-agnostic: both inputs are
uint8 IR frames of the same size.  It is used by ``scripts/characterise_dv.py``
and by the realism gate.
"""
from __future__ import annotations

import cv2
import numpy as np

cv2.setNumThreads(1)


def _gray(x) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.float64)


def _lapvar(x: np.ndarray) -> float:
    return float(cv2.Laplacian(x.astype(np.float32), cv2.CV_32F).var())


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Gaussian-window SSIM (11x11, sigma 1.5), computed in float64."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    k = (11, 11)
    s = 1.5
    mu_a = cv2.GaussianBlur(a, k, s)
    mu_b = cv2.GaussianBlur(b, k, s)
    va = cv2.GaussianBlur(a * a, k, s) - mu_a * mu_a
    vb = cv2.GaussianBlur(b * b, k, s) - mu_b * mu_b
    cov = cv2.GaussianBlur(a * b, k, s) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)
    return float(np.mean(num / den))


def radial_psd(residual: np.ndarray, n_bins: int | None = None) -> dict:
    """Radially averaged power spectral density of a residual image."""
    r = np.asarray(residual, dtype=np.float64)
    h, w = r.shape
    f = np.fft.fftshift(np.fft.fft2(r))
    p = np.abs(f) ** 2
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h // 2, w // 2
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2).astype(np.int32)
    nb = int(n_bins or min(h, w) // 2)
    freq, power = [], []
    for k in range(nb):
        m = rad == k
        if not m.any():
            continue
        freq.append(float(k) / nb)
        power.append(float(p[m].mean()))
    return {"freq": freq, "power": power}


def measure(before, after) -> dict:
    """Compare two IR frames and return the calibration descriptors."""
    b = _gray(before)
    a = _gray(after)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    psnr = float("inf") if mse <= 1e-12 else float(
        10.0 * np.log10((255.0 ** 2) / mse))
    res = a - b
    col = float(np.std(res.mean(axis=0)))
    row = float(np.std(res.mean(axis=1)))
    sb = float(np.std(b))
    hf_b = _lapvar(b)
    return {
        # global contrast retention (std ratio); >1 means added structure
        "ctr": float(np.std(a) / sb) if sb > 1e-9 else float("nan"),
        "hf_retention": float(_lapvar(a) / hf_b) if hf_b > 1e-9 else float("nan"),
        "mean_shift": float(a.mean() - b.mean()),
        "psnr": psnr,
        "ssim": ssim(b, a),
        "col_resid_std": col,
        "row_resid_std": row,
        "psd_radial": radial_psd(res),
        "n_pixels": int(a.size),
        "dtype": str(np.asarray(after).dtype),
    }
