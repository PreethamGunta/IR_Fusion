"""Apply an evidence gate to an Ultralytics training batch (GT boxes).

``batch`` is the dict the detector loss receives:
``bboxes`` (N,4) normalised xywh, ``cls`` (N,1), ``batch_idx`` (N,).  The gate
decides, per box, whether to keep it (``gated``/``random`` drop boxes) or how to
weight it (``soft``).  ``d_fast`` and ``severity`` are per-box arrays produced
upstream on the corrupted tile.
"""
from __future__ import annotations

import numpy as np
import torch

from .gate import decide

_DROP_KEYS = ("bboxes", "cls", "batch_idx")


def box_areas(bboxes: torch.Tensor) -> np.ndarray:
    """Normalised xywh -> area (w*h) as a numpy array."""
    if bboxes is None or len(bboxes) == 0:
        return np.zeros(0, dtype=np.float64)
    b = bboxes.detach().to("cpu", torch.float64)
    return (b[:, 2] * b[:, 3]).numpy()


def apply_gate(
    batch: dict,
    arm: str,
    d_fast,
    severity,
    d_star: float,
    rng: np.random.Generator | None = None,
):
    """Return ``(new_batch, box_weight)``.

    ``new_batch`` has the un-kept boxes removed for ``gated``/``random`` (and for
    ``soft`` keeps all boxes).  ``box_weight`` is a float32 tensor of per-box
    weights aligned with ``new_batch['bboxes']`` (ones except ``soft``).
    """
    bboxes = batch.get("bboxes")
    sizes = box_areas(bboxes)
    keep, w = decide(arm, d_fast, np.asarray(severity), sizes, d_star, rng)
    out = dict(batch)
    if arm in ("gated", "random"):
        keep_t = torch.as_tensor(keep, dtype=torch.bool)
        for k in _DROP_KEYS:
            v = batch.get(k)
            if v is not None and len(v) == keep_t.numel():
                out[k] = v[keep_t]
        weight = torch.ones(int(keep_t.sum()), dtype=torch.float32)
    else:
        weight = torch.as_tensor(w, dtype=torch.float32)
    return out, weight
