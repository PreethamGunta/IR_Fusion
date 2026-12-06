"""d* from the E00-fixed 2AFC curve (pre-registered fallback 2.5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

#: pre-registered operating point and fallback (FORECAST_LEDGER_v1.yaml).
PC_TARGET = 0.76
FALLBACK_D_STAR = 2.5


def dstar_from_2afc(
    rows: Iterable[Sequence[float]],
    pc_target: float = PC_TARGET,
    fallback: float = FALLBACK_D_STAR,
) -> tuple[float, bool]:
    """Interpolate ``d_fast`` where the 2AFC ``pc`` crosses ``pc_target``.

    Returns ``(d_star, used_fallback)``.  ``used_fallback`` is True when the
    crossing is outside the observed ``d_fast`` range (or the curve is flat), in
    which case ``fallback`` is returned and must be recorded.
    """
    arr = np.asarray(list(rows), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or arr.shape[0] < 2:
        return float(fallback), True
    d, pc = arr[:, 0], arr[:, 1]
    order = np.argsort(d, kind="stable")
    d, pc = d[order], pc[order]
    for i in range(d.size - 1):
        if pc[i] == pc[i + 1]:
            continue
        if (pc[i] - pc_target) * (pc[i + 1] - pc_target) <= 0.0:
            t = (pc_target - pc[i]) / (pc[i + 1] - pc[i])
            return float(d[i] + t * (d[i + 1] - d[i])), False
    return float(fallback), True


def write_dstar(
    out_json: str | Path,
    d_star: float,
    used_fallback: bool,
    meta: dict | None = None,
) -> Path:
    """Write ``d_star_fast.json`` + its ``.sha256`` sidecar and return the path."""
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "d_star_fast": float(d_star),
        "pc_target": PC_TARGET,
        "used_fallback": bool(used_fallback),
        "meta": meta or {},
    }
    text = json.dumps(payload, indent=1, sort_keys=True) + "\n"
    out.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    Path(str(out) + ".sha256").write_text(sha + "\n")
    return out
