"""privkd.damage — per-location quality target q(clean, deg) for RRG-lite.

Port of the prototype maths in spirit: q is the local Pearson correlation
between the clean and degraded grayscale patches (block = stride), clipped to
[0, 1] and upsampled.  It is affine-invariant (identity and gain/offset give
1.0) and drops under additive noise.
"""
from __future__ import annotations

import numpy as np


def _gray(x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., 0]
    return a


def q_target(clean, deg, stride: int = 16) -> np.ndarray:
    """Quality map in [0, 1], same HxW as the inputs."""
    c, d = _gray(clean), _gray(deg)
    if c.shape != d.shape:
        raise ValueError(f"shape mismatch {c.shape} vs {d.shape}")
    h, w = c.shape
    s = max(1, int(stride))
    q = np.ones((h, w), dtype=np.float64)
    for y0 in range(0, h, s):
        for x0 in range(0, w, s):
            cb = c[y0:y0 + s, x0:x0 + s].ravel()
            db = d[y0:y0 + s, x0:x0 + s].ravel()
            if cb.std() < 1e-9 or db.std() < 1e-9:
                v = 1.0 if np.allclose(cb, db) else 0.0
            else:
                v = float(np.corrcoef(cb, db)[0, 1])
            q[y0:y0 + s, x0:x0 + s] = np.clip(v, 0.0, 1.0)
    return q
