"""Evidence-gate label policies (pure NumPy; no torch).

A gate turns each GT box into a *level* (0 = full weight, 1..5 = severity-soft
weight, 6 = ignore) encoded into the class index as ``cls + nc*level``.  All four
arms compute ``d'_fast`` for **every** box (equal CPU cost); only the label
policy differs.
"""
from __future__ import annotations

import numpy as np

from . import NC, SIZE_BINS

IGNORE = 6

#: level -> weight (level 0 full; 1..5 severity-soft ``1-0.6*(s/5)^2``; 6 ignore).
LEVEL_WEIGHTS = (1.0, 0.976, 0.904, 0.784, 0.616, 0.4, 0.0)

POLICIES = ("plain", "soft", "random", "gated")


def size_bin(w: float, h: float) -> int:
    """0..3 by ``sqrt(w*h)`` against :data:`SIZE_BINS`."""
    u = float(np.sqrt(max(w, 0.0) * max(h, 0.0)))
    for i, edge in enumerate(SIZE_BINS):
        if u < edge:
            return i
    return len(SIZE_BINS)


def tile_severity(spec) -> int:
    """0 for a clean tile, else the maximum severity in the corruption spec."""
    if not spec:
        return 0
    return int(max(int(s) for _, s in spec))


def _dprime_fast_all(img_gray_u8, boxes: np.ndarray) -> np.ndarray:
    from ebudget.dprime import dprime_fast  # lazy: needs the 13 tree on sys.path

    n = boxes.shape[0]
    d = np.zeros(n, dtype=np.float64)
    for i in range(n):
        others = [boxes[j].tolist() for j in range(n) if j != i]
        d[i], _ = dprime_fast(img_gray_u8, boxes[i].tolist(), others)
    return d


def decide_levels(policy: str, img_gray_u8, boxes_xyxy, spec, d_star: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(levels int8, d_fast float)`` for one tile's GT boxes."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected {POLICIES}")
    boxes = (np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
             if boxes_xyxy is not None and len(boxes_xyxy) else np.zeros((0, 4)))
    n = boxes.shape[0]
    d_fast = _dprime_fast_all(img_gray_u8, boxes)  # always, in every arm
    levels = np.zeros(n, dtype=np.int8)
    if policy == "plain":
        pass
    elif policy == "soft":
        levels[:] = tile_severity(spec)
    elif policy == "gated":
        levels[d_fast < float(d_star)] = IGNORE
    elif policy == "random":
        gated_ignore = d_fast < float(d_star)
        bins = np.array([size_bin(b[2] - b[0], b[3] - b[1]) for b in boxes],
                        dtype=np.int64)
        for b in range(len(SIZE_BINS) + 1):
            idx = np.flatnonzero(bins == b)
            k = int(gated_ignore[idx].sum())
            if k:
                drop = rng.choice(idx, size=min(k, idx.size), replace=False)
                levels[drop] = IGNORE
    return levels, d_fast


def encode_cls(cls: np.ndarray, levels, nc: int = NC) -> np.ndarray:
    """``cls + nc*level`` as float32, shape (n,1)."""
    c = np.asarray(cls, dtype=np.float32).reshape(-1, 1)
    lv = np.asarray(levels, dtype=np.float32).reshape(-1, 1)
    return c + float(nc) * lv


def decode_cls(cls_t, nc: int = NC):
    """Split ``cls + nc*level`` into ``(cls, level)`` for numpy or torch."""
    try:
        import torch
        if isinstance(cls_t, torch.Tensor):
            c = torch.remainder(cls_t, nc)
            lv = torch.div(cls_t, nc, rounding_mode="floor")
            return c, lv
    except Exception:
        pass
    a = np.asarray(cls_t)
    return (a % nc).astype(np.float32), (a // nc).astype(np.int64)
