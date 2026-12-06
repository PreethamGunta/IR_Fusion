#!/usr/bin/env python3
"""X06 report: pi = (R_obs - R_NPW) / (R_PW - R_NPW) per model x family."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import stats, table, verdict  # noqa: E402

FAMILIES = ("CS", "RS", "PF")


def _fit_psi(rows):
    ld = np.log10(np.maximum(np.asarray(rows["d_npw_pred"], dtype=np.float64), 1e-12))
    y = np.asarray(rows["hit01"], dtype=np.float64)
    return stats.logistic_fit(ld[:, None], y)


def _p(rows, key, beta):
    return stats.logistic_predict(
        np.log10(np.maximum(np.asarray(rows[key], dtype=np.float64), 1e-12))[:, None],
        beta)


def _pi(rows, beta):
    r_obs = float(np.mean(rows["hit01"]))
    r_pw = float(np.mean(_p(rows, "d_pw_pred", beta)))
    r_npw = float(np.mean(_p(rows, "d_npw_pred", beta)))
    den = r_pw - r_npw
    return (r_obs - r_npw) / den if abs(den) > 1e-9 else float("nan"), r_obs, r_pw, r_npw


def _boot(rows, beta, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    imgs = np.unique(np.asarray(rows["image_id"], dtype=np.int64))
    idx = {int(i): np.nonzero(np.asarray(rows["image_id"], dtype=np.int64) == i)[0]
           for i in imgs}
    out = []
    for _ in range(int(n)):
        pick = rng.choice(imgs, size=len(imgs), replace=True)
        sel = np.concatenate([idx[int(i)] for i in pick])
        v = _pi({k: np.asarray(val)[sel] for k, val in rows.items()}, beta)[0]
        if np.isfinite(v):
            out.append(v)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))] if out else [float("nan")] * 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    result = {}
    flags = []
    for m in models:
        wdir = EXP / "results" / "X06" / m / "W"
        wfiles = sorted(wdir.glob("*.csv.gz"))
        if not wfiles:
            result[m] = {"error": "no W rows"}
            continue
        beta = _fit_psi(table.concat_tables(wfiles))
        result[m] = {}
        for fam in FAMILIES:
            files = sorted((EXP / "results" / "X06" / m / fam).glob("*.csv.gz"))
            if not files:
                result[m][fam] = {"error": "no rows"}
                continue
            rows = table.concat_tables(files)
            pi, ro, rpw, rnpw = _pi(rows, beta)
            ci = _boot(rows, beta)
            draws = sorted(set(np.asarray(rows.get("draw", [0])).astype(int)))
            per_draw = []
            for d in draws:
                sel = np.asarray(rows["draw"]).astype(int) == d
                per_draw.append(_pi({k: np.asarray(v)[sel] for k, v in rows.items()},
                                    beta)[0])
            spread = float(np.nanmax(per_draw) - np.nanmin(per_draw)) if per_draw else 0.0
            if spread > 0.3:
                flags.append(f"{m}/{fam} seed spread {spread:.2f}")
            result[m][fam] = {"pi": pi, "ci95": ci, "R_obs": ro, "R_pw": rpw,
                              "R_npw": rnpw, "draws": draws, "seed_spread": spread,
                              "n_objects": int(len(rows))}

    cs = [result[m].get("CS", {}).get("pi") for m in models
          if isinstance(result.get(m), dict)]
    cs = [v for v in cs if v is not None and np.isfinite(v)]
    if cs:
        mean_cs = float(np.mean(cs))
        if mean_cs <= 0.4:
            decision = "PASS"
        elif mean_cs >= 0.6:
            decision = "PW-LIKE"
        else:
            decision = "INCONCLUSIVE"
            flags.append("add 3 draws x 2 sigma")
    else:
        decision = "INCONCLUSIVE"
        flags.append("no CS rows")
    verdict.write_verdict("X06", decision, {"per_model": result, "flags": flags},
                          {"npw_like": 0.4, "pw_like": 0.6},
                          models, len(models), out)
    print(f"[x06_report] {decision} CS mean pi={np.mean(cs) if cs else float('nan'):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
