"""Contrast titration fallback (X18T): b + alpha * (I - b) in object masks."""
from __future__ import annotations

import numpy as np

from . import dprime


def titrate(img, boxes, alpha) -> np.ndarray:
    out = np.asarray(img, dtype=np.float64).copy()
    h, w = out.shape[:2]
    alphas = alpha if isinstance(alpha, (list, tuple, np.ndarray)) else [alpha] * len(boxes)
    for b, a in zip(boxes, alphas):
        x1, y1, x2, y2 = (float(v) for v in (b[2:6] if len(b) == 6 else b[:4]))
        L = dprime.window_side(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        sx, sy = dprime._start(cx, L), dprime._start(cy, L)
        win = dprime.extract_window(out, cx, cy, L)
        bw = dprime._win_box((x1, y1, x2, y2), sx, sy, L)
        ring = dprime.ring_mask(L, bw, [])
        bg, _ = dprime.ring_background(win, ring)
        m = dprime.object_mask(L, bw)
        corrected = bg + float(a) * (win - bg)
        blend = win + m * (corrected - win)
        y0 = sy
        x0 = sx
        ys, ye = max(0, y0), min(h, y0 + L)
        xs, xe = max(0, x0), min(w, x0 + L)
        if ye <= ys or xe <= xs:
            continue
        out[ys:ye, xs:xe] = blend[ys - y0:ye - y0, xs - x0:xe - x0]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
