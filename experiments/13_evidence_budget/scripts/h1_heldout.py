#!/usr/bin/env python3
"""Evaluate the frozen H1 law on held-out operators (synthetic half)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import h1law, ledger, paths, stats, verdict  # noqa: E402

PRIMARY = ["e00fix_s0", "e00fix_s1", "e00fix_s2"]
SECONDARY = ["yolo12m_ir_s0", "yolo26s_ir_s0"]
T0 = time.time()


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_law(path) -> None:
    p = Path(path)
    side = p.with_suffix(p.suffix + ".sha256")
    if not p.exists() or not side.exists():
        print(f"BLOCKED: law or hash missing for {p}")
        raise SystemExit(4)
    if side.read_text().split()[0].strip() != _sha(p):
        print("BLOCKED: law hash does not verify")
        raise SystemExit(4)
    if side.stat().st_mtime >= T0:
        print("BLOCKED: law hash is not older than this run")
        raise SystemExit(4)


def _selection(table, families):
    return np.isin(np.asarray(table["family"]).astype(str), list(families))


def _metrics(y, preds, seed, image):
    out = {}
    for name, p in preds.items():
        out[name] = {"auc": stats.auc(y, p), "logloss": stats.logloss(y, p),
                     "brier": stats.brier(y, p)}
    yb = np.asarray(y, dtype=bool)
    fas = {k: stats.fast_weighted_auc_factory(yb, preds[k]) for k in preds}
    for a, b in (("M2", "B2"), ("M2", "Learned")):
        delta = lambda w: fas[a](w) - fas[b](w)  # noqa: E731
        boots = stats.hier_boot(seed, image, delta, n_boot=2000, seed=0)
        obs = fas[a](np.ones(len(y))) - fas[b](np.ones(len(y)))
        out[f"dAUC_{a}_{b}"] = {
            "mean": float(obs),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_le0": float(np.mean(boots <= 0)),
            "boot_mean": float(np.mean(boots)),
        }
    return out


def _cell_errors(table, p, min_n=50):
    fam = np.asarray(table["family"]).astype(str)
    sev = np.asarray(table["sev"], dtype=np.float64)
    size = np.asarray(table["size"], dtype=np.float64)
    y = np.asarray(table["hit01"], dtype=np.float64)
    terc = np.zeros(len(size), int)
    if len(size) > 2:
        q = np.quantile(size, [1 / 3, 2 / 3])
        terc = np.searchsorted(q, size, side="right")
    rows = []
    for f in sorted(set(fam)):
        for s in sorted(set(sev[fam == f])):
            for t in range(3):
                m = (fam == f) & (sev == s) & (terc == t)
                if m.sum() < min_n:
                    continue
                obs = float(np.mean(y[m]))
                pred = float(np.mean(p[m]))
                rows.append({"family": f, "sev": int(s), "size_tercile": t,
                             "n": int(m.sum()), "obs": obs, "pred": pred,
                             "err": obs - pred})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["primary", "secondary"], default="primary")
    ap.add_argument("--law", required=True)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--tables", default=None)
    ap.add_argument("--preds-index-dir", default=None)
    args = ap.parse_args()

    verify_law(args.law)
    law = json.loads(Path(args.law).read_text())
    models = law.get("models_list") or (PRIMARY if args.set == "primary" else SECONDARY)
    families = h1law.HELDOUT_PRIMARY

    if args.synthetic:
        print(f"SYNTHETIC H1 heldout n={args.synthetic} set={args.set}")
        held = h1law.synthetic_table(args.synthetic, seed=23, heldout=True,
                                     model=models[0])
        fit4 = h1law.synthetic_table(args.synthetic, seed=31, heldout=False,
                                     model=models[0])
        fit4 = {k: np.asarray(v)[np.isin(fit4["family"],
                                         list(h1law.FIT4) + ["clean"])] for k, v in fit4.items()}
    else:
        paths.require_locked_params()
        ledger.assert_frozen()
        tables = Path(args.tables or law.get("tables", ""))
        if not tables or not tables.exists():
            print("BLOCKED: --tables missing")
            return 4
        idx_dir = Path(args.preds_index_dir) if args.preds_index_dir else \
            EXP / "results" / "preds_index"
        held = h1law.assemble_table(tables, models, idx_dir, families=families)
        fit4 = h1law.assemble_table(tables, models, idx_dir,
                                    families=tuple(h1law.FIT4) + ("clean",))

    y = np.asarray(held["hit01"], dtype=np.float64)
    preds = h1law.predict_all(held, law)
    seed = np.asarray(held["model"]).astype(str)
    image = np.asarray(held["image_id"], dtype=np.int64)
    metrics = _metrics(y, preds, seed, image)
    cells = _cell_errors(held, preds["M2"])
    flags = [c for c in cells if abs(c["err"]) > 0.10]

    # shift vs shape (per model, mean share)
    shifts = []
    for m, pm in law["models"].items():
        sub = {k: np.asarray(v)[seed == m] for k, v in held.items()}
        if len(sub["size"]) > 20:
            shifts.append(h1law.shift_shape(sub, pm))
    share = float(np.nanmean([s["share_shift"] for s in shifts
                              if s["share_shift"] is not None])) if shifts else None

    d_b2 = metrics["dAUC_M2_B2"]
    d_ln = metrics["dAUC_M2_Learned"]
    primary_pass = (d_b2["mean"] >= 0.02 and d_b2["ci95"][0] > 0 and
                    d_ln["mean"] >= 0.02 and d_ln["ci95"][0] > 0)
    decision = "PASS" if primary_pass else "FAIL"

    # FIT4 robustness: refit on four fit operators and re-evaluate held-out
    fit4_params = h1law.fit_all(fit4, learned_dir=None)
    preds4 = h1law.predict_all(held, fit4_params)
    fas = stats.fast_weighted_auc_factory(np.asarray(y, bool), preds4["M2"])
    fas2 = stats.fast_weighted_auc_factory(np.asarray(y, bool), preds4["B2"])
    w = np.ones(len(y))
    d4 = float(fas(w) - fas2(w))
    fit4_ok = not (primary_pass and d4 < 0.02)
    if not fit4_ok:
        decision = "INCONCLUSIVE"

    observed = {
        "predictors": metrics,
        "shift_shape": shifts,
        "share_shift": share,
        "fit4_dAUC_M2_B2": d4,
        "fit4_consistent": fit4_ok,
        "n_rows": int(len(y)),
        "n_models": int(len(set(seed))),
        "cells_ge50": len(cells),
        "cells_error_gt10pp": flags,
        "heldout_families": list(families),
    }
    thresholds = {"M2_minus_B2": 0.02, "M2_minus_Learned": 0.02,
                  "fit4_min_delta": 0.02, "cell_err_pp": 10.0}
    table_md = "| contrast | mean | 95% CI | p(<=0) |\n|---|---:|---|---:|\n" + \
        "".join(f"| {k} | {v['mean']:+.4f} | "
                f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_le0']:.3f} |\n"
                for k, v in metrics.items() if k.startswith("dAUC"))
    verdict.write_verdict(f"H1_synth_{args.set}", decision, observed, thresholds,
                          models, len(set(seed)),
                          EXP / "results" / f"H1_synth_{args.set}",
                          table_md=table_md)
    print(f"[h1_heldout] {args.set}: {decision} dAUC(M2-B2)={d_b2['mean']:+.4f} "
          f"dAUC(M2-Learned)={d_ln['mean']:+.4f} fit4={d4:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
