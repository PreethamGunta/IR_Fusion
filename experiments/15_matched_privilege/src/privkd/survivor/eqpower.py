"""Equal-power artifact suite (Survivor B, Test 2). Residual RMS = sigma pre-clip."""
from __future__ import annotations

import numpy as np

from dirkd import tcorrupt_shim as tc

ARTS = ("white", "colstripe", "rowstripe", "block8", "deadline", "smooth")


def _scale(r: np.ndarray, sigma: float) -> np.ndarray:
    r = r - r.mean()
    rms = float(np.sqrt(np.mean(r ** 2)))
    return r * (float(sigma) / rms) if rms > 0 else r


def residual(art: str, sigma: float, stem: str, shape: tuple[int, int],
             f: float = 0.01) -> np.ndarray:
    h, w = shape
    rng = np.random.default_rng(tc.seed_for(4242, "eqp", art, float(sigma), stem))
    if art == "white":
        r = rng.normal(0, 1, (h, w))
    elif art == "colstripe":
        r = np.repeat(rng.normal(0, 1, (1, w)), h, axis=0)
    elif art == "rowstripe":
        r = np.repeat(rng.normal(0, 1, (h, 1)), w, axis=1)
    elif art == "block8":
        b = rng.normal(0, 1, (int(np.ceil(h / 8)), int(np.ceil(w / 8))))
        r = np.repeat(np.repeat(b, 8, axis=0), 8, axis=1)[:h, :w]
    elif art == "deadline":
        r = np.zeros((h, w))
        rows = rng.random(h) < f
        cols = rng.random(w) < f
        A = float(sigma) / np.sqrt(max(2 * f - f * f, 1e-9))
        r[rows, :] = rng.choice([-A, A], size=(int(rows.sum()), w)) if rows.any() else 0
        r[:, cols] = rng.choice([-A, A], size=(h, int(cols.sum()))) if cols.any() else r[:, cols]
        return r  # already RMS sigma by construction (pre-clip)
    elif art == "smooth":
        import cv2
        r = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 48)
    else:
        raise ValueError(f"unknown artifact {art!r}")
    return _scale(r.astype(np.float64), float(sigma))


def apply_artifact(img_u8: np.ndarray, art: str, sigma: float, stem: str,
                   f: float = 0.01) -> tuple[np.ndarray, float]:
    """Add the residual (same to all channels), clip; return (img, post_clip_rms)."""
    a = np.asarray(img_u8)
    gray = a[..., 0] if a.ndim == 3 else a
    r = residual(art, float(sigma), stem, gray.shape, f=f)
    out = np.clip(gray.astype(np.float64) + r, 0, 255)
    post = float(np.sqrt(np.mean((out - gray) ** 2)))
    res = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    if a.ndim == 3:
        res = np.stack([res] * a.shape[2], axis=-1)
    return res, post


def calibrate_deadline(images: list[np.ndarray], sigma: float) -> float:
    """Bisect f so mean post-clip RMS is within 10% of sigma (123 calibration)."""
    best_f, best_err = 0.01, None
    for f in (0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25):
        posts = []
        for i, im in enumerate(images[:50]):
            _, post = apply_artifact(im, "deadline", float(sigma), f"cal{i}", f=f)
            posts.append(post)
        err = abs(np.mean(posts) - float(sigma)) / float(sigma)
        if best_err is None or err < best_err:
            best_f, best_err = f, err
        if err <= 0.10:
            break
    return float(best_f)
