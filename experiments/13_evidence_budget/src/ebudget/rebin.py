"""Re-bin KD gain by d' (X09): ledger bins, floor/peak, chi-square structure."""
from __future__ import annotations

import numpy as np

LEDGER_MIN, LEDGER_MAX, LEDGER_STEP = -1.0, 1.5, 0.25


def bin_edges() -> np.ndarray:
    """Lower edges of the ledger bins on log10 d_obs_npw."""
    return np.arange(LEDGER_MIN, LEDGER_MAX + 1e-9, LEDGER_STEP)


def assign_bins(log10_d: np.ndarray) -> np.ndarray:
    e = bin_edges()
    return np.clip(np.searchsorted(e, np.asarray(log10_d), side="right") - 1, 0,
                   len(e) - 1)


def mean_gain_by_bin(gain: np.ndarray, log10_d: np.ndarray,
                     fill: float = np.nan) -> np.ndarray:
    """Per-bin mean gain; empty bins are ``fill``."""
    e = bin_edges()
    b = assign_bins(log10_d)
    out = np.full(len(e), fill, dtype=np.float64)
    for i in range(len(e)):
        m = b == i
        if m.any():
            out[i] = float(np.nanmean(np.asarray(gain)[m]))
    return out


def floor_dprime(gain: np.ndarray, envelope: np.ndarray,
                 edges: np.ndarray | None = None) -> float | None:
    """Lowest bin from which gain exceeds the envelope in that and the next bin,
    with all lower bins inside the envelope. Returns the lower edge or None."""
    g = np.asarray(gain, dtype=np.float64)
    env = np.asarray(envelope, dtype=np.float64)
    edges = edges if edges is not None else bin_edges()
    n = min(len(g), len(env))
    if n < 2:
        return None
    exc = np.abs(g[:n]) > env[:n]
    for b in range(n - 1):
        if exc[b] and exc[b + 1] and not exc[:b].any():
            return float(edges[b])
    return None


def peak_bin(gain: np.ndarray) -> int:
    g = np.asarray(gain, dtype=np.float64)
    return int(np.nanargmax(g)) if g.size else -1


def chi2_structure(gain: np.ndarray, se: np.ndarray) -> float:
    """Chi-square p of 'gain has no d' structure' (constant-gain null)."""
    g = np.asarray(gain, dtype=np.float64)
    s = np.asarray(se, dtype=np.float64)
    m = np.isfinite(g) & np.isfinite(s) & (s > 0)
    if m.sum() < 2:
        return 1.0
    mu = float(np.average(g[m], weights=1.0 / s[m] ** 2))
    stat = float(((g[m] - mu) ** 2 / s[m] ** 2).sum())
    from scipy import stats as _st
    return float(_st.chi2.sf(stat, int(m.sum()) - 1))


def common_floor(floors, median_bin_of=None) -> bool:
    """>= 3 interventions within +-1 bin of their median, median in [0.5, 2]."""
    f = [x for x in floors if x is not None]
    if len(f) < 3:
        return False
    med = float(np.median(f))
    in_range = sum(1 for x in f if abs(x - med) <= 1.0 * LEDGER_STEP * 4)
    return in_range >= 3 and 0.5 <= med <= 2.0
