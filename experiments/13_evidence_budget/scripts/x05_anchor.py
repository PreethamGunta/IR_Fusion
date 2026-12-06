#!/usr/bin/env python3
"""X05 anchor: clean-val M2 vs B1/B2 with image-grouped CV."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import baselines, ledger, paths, stats, verdict  # noqa: E402
from ebudget.outcomes import evaluate, hits_table, r0_check  # noqa: E402
from ebudget.table import concat_tables  # noqa: E402

REF_AP = 0.58757


def _clean_table(tables_dir):
    files = sorted(Path(tables_dir).glob("dprime_val_clean.csv.gz"))
    if not files:
        return None
    return concat_tables(files)


def _with_hits(base, models, idx_dir):
    parts = []
    gt = json.loads(paths.gt_path("val").read_text())
    for m in models:
        ip = idx_dir / f"{m}_val_full.json"
        if not ip.exists():
            print(f"[x05] skip {m}: no index")
            continue
        idx = json.loads(ip.read_text())
        pf = Path(idx["preds_dir"]) / "clean.json"
        if not pf.exists():
            print(f"[x05] skip {m}: no clean preds")
            continue
        preds = json.loads(pf.read_text())
        hits = hits_table(gt, preds, fppi=(0.1,))
        lookup = {(r["image_id"], r["gt_id"]): r["hit01"] for r in hits}
        part = {k: np.asarray(v) for k, v in base.items()}
        part["hit01"] = np.array([lookup.get((int(a), int(b)), 0) for a, b in
                                  zip(base["image_id"], base["gt_id"])], dtype=np.float64)
        part["model"] = np.array([m] * len(part["hit01"]))
        parts.append(part)
    if not parts:
        return None
    out = {}
    for k in parts[0]:
        vals = [p[k] for p in parts]
        out[k] = np.concatenate([v.astype(str) if v.dtype.kind in "US" else
                                 v.astype(np.float64) for v in vals])
    return out


def _fit_predict(train, test):
    y = train["hit01"]
    best = None
    for obs in ("npw", "pw"):
        X1 = np.log10(np.maximum(train[f"log10_obs_{obs}"], -2.0))[:, None]
        X2 = np.column_stack([train[f"log10_obs_{obs}"],
                              np.log10(np.maximum(train["size"], 1e-6))])
        b1 = stats.logistic_fit(X1, y)
        b2 = stats.logistic_fit(X2, y)
        ll = stats.logloss(y, stats.logistic_predict(X2, b2))
        if best is None or ll < best[0]:
            best = (ll, obs, b1, b2)
    _, obs, bM1, bM2 = best
    clean = np.asarray(train["family"]).astype(str) == "clean"
    ze = np.quantile(train["z_obs"][clean], [0.25, 0.5, 0.75]) if clean.sum() >= 8 else None
    b1 = baselines.fit_b1(train, z_edges=ze)
    b2 = baselines.fit_b2(train)
    ld = test[f"log10_obs_{obs}"]
    X1 = ld[:, None]
    X2 = np.column_stack([ld, np.log10(np.maximum(test["size"], 1e-6))])
    return {
        "M1": stats.logistic_predict(X1, bM1),
        "M2": stats.logistic_predict(X2, bM2),
        "B1": baselines.predict_b1(b1, test),
        "B2": baselines.predict_b2(b2, test),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="e00fix_s0,e00fix_s1,e00fix_s2")
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--preds-index-dir", default=None)
    args = ap.parse_args()
    paths.require_locked_params()
    ledger.assert_frozen()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    idx_dir = Path(args.preds_index_dir) if args.preds_index_dir else \
        EXP / "results" / "preds_index"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # R0: the original E00 must reproduce 0.58757 on clean val
    r0 = None
    e00 = idx_dir / "e00_ir_val_full.json"
    if e00.exists():
        idx = json.loads(e00.read_text())
        pf = Path(idx["preds_dir"]) / "clean.json"
        if pf.exists():
            gt = json.loads(paths.gt_path("val").read_text())
            api = r0_check(gt, json.loads(pf.read_text()))
            r0 = api
            print(f"[x05] R0 e00_ir clean AP={api:.5f} (ref {REF_AP:.5f})")
            if abs(api - REF_AP) > 5e-4:
                print("[x05] WARNING: R0 outside 5e-4")

    base = _clean_table(args.tables)
    if base is None:
        print(f"BLOCKED: no clean dprime table under {args.tables}")
        return 4
    tbl = _with_hits(base, models, idx_dir)
    if tbl is None:
        print("BLOCKED: no model clean predictions")
        return 4

    imgs = np.unique(np.asarray(tbl["image_id"], dtype=np.int64))
    perm = np.random.default_rng(0).permutation(len(imgs))
    folds = np.array_split(perm, 5)
    pred = {k: np.full(len(tbl["size"]), np.nan) for k in ("M1", "M2", "B1", "B2")}
    for f in folds:
        test_imgs = set(int(i) for i in imgs[f])
        te = np.isin(tbl["image_id"].astype(np.int64), list(test_imgs))
        tr = ~te
        sub_tr = {k: np.asarray(v)[tr] for k, v in tbl.items()}
        sub_te = {k: np.asarray(v)[te] for k, v in tbl.items()}
        pp = _fit_predict(sub_tr, sub_te)
        for k in pred:
            pred[k][te] = pp[k]

    y = np.asarray(tbl["hit01"], dtype=np.float64)
    aucs = {k: stats.auc(y, v) for k, v in pred.items()}
    best_base = max(aucs["B1"], aucs["B2"])
    delta = aucs["M2"] - best_base
    p0 = float(np.mean(y))
    ll_m2 = stats.logloss(y, pred["M2"])
    ll_null = stats.logloss(y, np.full(len(y), p0))
    dev = 1.0 - ll_m2 / ll_null if ll_null > 0 else 0.0

    yb = y.astype(bool)
    fas = {k: stats.fast_weighted_auc_factory(yb, v) for k, v in pred.items()}
    b1f, b2f, m2f = fas["B1"], fas["B2"], fas["M2"]

    def contrast(w):
        return m2f(w) - max(b1f(w), b2f(w))

    boots = stats.hier_boot(np.asarray(tbl["model"]).astype(str),
                            np.asarray(tbl["image_id"], dtype=np.int64),
                            contrast, n_boot=2000, seed=0)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    if delta >= 0.02 and ci[0] > 0 and dev >= 0.30:
        decision = "PASS"
    elif delta < 0:
        decision = "FAIL-M2-worse"
    elif best_base >= 0.85:
        decision = "FAIL-saturation"
    else:
        decision = "FAIL-equal"

    observed = {"auc": aucs, "delta_auc": float(delta),
                "delta_ci95": ci, "deviance_explained": float(dev),
                "r0_e00_clean_AP": r0, "n_rows": int(len(y)),
                "n_models": int(len(models))}
    table_md = "| predictor | AUC |\n|---|---:|\n" + \
        "".join(f"| {k} | {v:.4f} |\n" for k, v in aucs.items()) + \
        f"| M2 - max(B1,B2) | {delta:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] |\n"
    verdict.write_verdict("X05", decision, observed,
                          {"min_delta_auc": 0.02, "min_deviance": 0.30},
                          models, len(models), out, table_md=table_md)
    print(f"[x05] {decision}: dAUC={delta:+.4f} CI[{ci[0]:+.4f},{ci[1]:+.4f}] "
          f"dev={dev:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
