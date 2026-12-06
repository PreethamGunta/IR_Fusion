"""H3 learning-metric helpers (mPC over held-out cells) and contrast tests."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

#: families removed from the held-out primary set (experiment 13, S2_crossover).
S2_CROSSOVER = "S2_crossover"

#: severities used by the H3 metric.
H3_SEVERITIES = (1, 3, 5)


def h3_cells(
    families: Sequence[str],
    severities: Sequence[int] = H3_SEVERITIES,
    exclude: Sequence[str] = (S2_CROSSOVER,),
) -> list[tuple[str, int]]:
    """The 21 cells: HELDOUT families minus ``exclude`` x ``severities``."""
    fams = [f for f in families if f not in set(exclude)]
    return [(f, int(s)) for f in fams for s in severities]


def mPC(ap_arm: Mapping[tuple[str, int], float],
        ap_clean: Mapping[tuple[str, int], float],
        cells: Sequence[tuple[str, int]]) -> float:
    """Mean per-cell ``AP_arm / AP_clean`` with equal cell weight."""
    ratios = []
    for c in cells:
        clean = float(ap_clean[c])
        if clean <= 0:
            raise ValueError(f"clean AP must be > 0 for cell {c}")
        ratios.append(float(ap_arm[c]) / clean)
    return float(np.mean(ratios)) if ratios else float("nan")


def paired_bootstrap_p(diff: Sequence[float], n_resamples: int = 10_000,
                       seed: int = 0) -> float:
    """One-sided paired bootstrap p-value for ``mean(diff) > 0``."""
    d = np.asarray(diff, dtype=np.float64)
    if d.size == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_resamples, d.size))
    means = d[idx].mean(axis=1)
    # p = P(bootstrap mean <= 0)
    return float((means <= 0).mean())


def holm(pvals: Sequence[float], alpha: float = 0.05) -> list[float]:
    """Holm step-down adjusted p-values (input order preserved)."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * p[i]
        running = max(running, val)
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def h3_contrasts(mpc_by_arm_seed: Mapping[str, Sequence[float]]) -> dict:
    """Return the pre-registered contrasts (gated vs each other arm).

    ``mpc_by_arm_seed`` maps arm name -> per-seed mPC (paired by seed index).
    Returns ``{contrast: {"mean_pp", "p", "p_holm"}}`` for
    ``gated-plain``, ``gated-soft``, ``gated-random``.
    """
    g = np.asarray(mpc_by_arm_seed["gated"], dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    names = []
    pvals = []
    for other in ("plain", "soft", "random"):
        o = np.asarray(mpc_by_arm_seed[other], dtype=np.float64)
        if o.shape != g.shape:
            raise ValueError(f"seed mismatch gated vs {other}")
        diff = g - o
        name = f"gated-{other}"
        out[name] = {"mean_pp": float(diff.mean()) * 100.0,
                     "p": paired_bootstrap_p(diff)}
        names.append(name)
        pvals.append(out[name]["p"])
    for name, ph in zip(names, holm(pvals)):
        out[name]["p_holm"] = ph
    return out
