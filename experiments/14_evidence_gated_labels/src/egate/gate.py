"""Evidence-gated label policies for H3 (experiment 14).

Four arms, exactly as pre-registered in
``experiments/13_evidence_budget/prereg/FORECAST_LEDGER_v1.yaml``:

======  =====================================================================
plain   keep all labels
soft    per-box weight ``w(s) = 1 - 0.6*(s/5)^2``, ``s`` = tile sampled severity
random  ignore the same number of boxes per size tercile as ``gated`` would
gated   ignore a box when ``d'_fast`` on the corrupted tile is below ``d*_fast``
======  =====================================================================

The gate is a pure function of per-box evidence: it never touches pixels.  The
trainer calls :func:`decide` on each batch and drops / down-weights GT boxes
before the detector loss.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

ARMS = ("plain", "soft", "random", "gated")

#: size-tercile boundaries are computed per batch (equal-count terciles).
N_TERCILES = 3


def soft_weight(severity: Sequence[float] | np.ndarray) -> np.ndarray:
    """``w(s) = 1 - 0.6*(s/5)^2`` clipped to ``[0.4, 1]`` for ``s in [0, 5]``."""
    s = np.clip(np.asarray(severity, dtype=np.float64), 0.0, 5.0)
    return 1.0 - 0.6 * (s / 5.0) ** 2


def size_terciles(sizes: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return a 0/1/2 tercile index per box (by area), equal-count where possible.

    Ties are broken by a stable sort, so the mapping is deterministic for a given
    batch.  ``sizes`` are box areas (any positive scale).
    """
    a = np.asarray(sizes, dtype=np.float64)
    n = a.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(a, kind="stable")
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    # equal-count terciles: floor(rank * 3 / n)
    return np.minimum((ranks * N_TERCILES) // n, N_TERCILES - 1)


def _random_ignore_same_count(
    gated_keep: np.ndarray, terc: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Per tercile, drop as many boxes as ``gated`` dropped, chosen at random."""
    keep = np.ones_like(gated_keep, dtype=bool)
    for t in range(N_TERCILES):
        idx = np.flatnonzero(terc == t)
        if idx.size == 0:
            continue
        n_ignore = int((~gated_keep[idx]).sum())
        if n_ignore:
            drop = rng.choice(idx, size=min(n_ignore, idx.size), replace=False)
            keep[drop] = False
    return keep


def decide(
    arm: str,
    d_fast: Sequence[float] | np.ndarray,
    severity: Sequence[float] | np.ndarray,
    sizes: Sequence[float] | np.ndarray,
    d_star: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(keep_mask, weight)`` for one batch of GT boxes.

    Parameters
    ----------
    arm
        One of :data:`ARMS`.
    d_fast
        ``d'_fast`` per box on the corrupted tile (experiment 13 estimator).
    severity
        Sampled severity (0-5) of the tile each box belongs to.
    sizes
        Box areas (for the ``random`` arm's size terciles).
    d_star
        Pre-registered threshold; ``gated`` keeps boxes with ``d_fast >= d_star``.
    rng
        Required for ``random`` only; other arms ignore it.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    d = np.asarray(d_fast, dtype=np.float64)
    n = d.shape[0]
    if arm == "plain":
        return np.ones(n, dtype=bool), np.ones(n, dtype=np.float64)
    if arm == "soft":
        return np.ones(n, dtype=bool), soft_weight(severity)
    gated_keep = d >= float(d_star)
    if arm == "gated":
        return gated_keep, np.ones(n, dtype=np.float64)
    # random
    if rng is None:
        raise ValueError("arm 'random' needs an rng")
    terc = size_terciles(sizes)
    return _random_ignore_same_count(gated_keep, terc, rng), np.ones(
        n, dtype=np.float64
    )


def ignored_share(
    arm: str,
    d_fast: Sequence[float] | np.ndarray,
    severity: Sequence[float] | np.ndarray,
    sizes: Sequence[float] | np.ndarray,
    d_star: float,
    rng: np.random.Generator | None = None,
) -> float:
    """Fraction of boxes that are dropped or zero-weighted (H3-share)."""
    keep, w = decide(arm, d_fast, severity, sizes, d_star, rng)
    ignored = (~keep).astype(np.float64) + keep * (1.0 - w)
    return float(ignored.mean()) if len(ignored) else 0.0
