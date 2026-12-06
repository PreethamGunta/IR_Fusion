#!/usr/bin/env python3
"""X18T fallback: contrast titration alpha50 vs the d_star prediction."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import dprime, imageio_dv, ledger, paths, table, titration, verdict  # noqa: E402
import tcorrupt as tc  # noqa: E402

ALPHAS = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.125, 0.088)
FIT = ("O1_defocus", "D1_netd", "T1_jpeg")
HELD = ("A1_fog", "O2_inertia", "T2_h264")


def _dstar():
    p = EXP / "prereg" / "d_star.json"
    if not p.exists():
        print("BLOCKED: prereg/d_star.json missing")
        raise SystemExit(4)
    return float(json.loads(p.read_text()).get("d_star_obs", 2.5))


def _alpha50(ds, alphas, target):
    ds = np.asarray(ds, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    order = np.argsort(al)
    al, ds = al[order], ds[order]
    for i in range(len(al) - 1):
        if (ds[i] - target) * (ds[i + 1] - target) <= 0 and ds[i] != ds[i + 1]:
            t = (target - ds[i]) / (ds[i + 1] - ds[i])
            return float(al[i] + t * (al[i + 1] - al[i]))
    return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-images", type=int, default=300)
    args = ap.parse_args()
    paths.require_locked_params()
    ledger.assert_frozen()
    dstar = _dstar()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img_paths = imageio_dv.list_images("val")
    boxes = imageio_dv.load_gt_boxes("val")
    perm = np.random.default_rng(0).permutation(len(img_paths))
    ids = [int(i) for i in perm[:args.n_images]]

    result = {}
    for group, fams in (("fit", FIT), ("held", HELD)):
        for fam in fams:
            if paths.time_guard():
                return 3
            fp = out / f"{fam}_sev3.json"
            if fp.exists():
                result[fam] = json.loads(fp.read_text())
                continue
            obs, pred, rows = [], [], []
            for idx in ids:
                img = cv2.imread(str(img_paths[idx]), cv2.IMREAD_GRAYSCALE)
                items = boxes.get(idx, [])
                if not items:
                    continue
                xyxy = [tuple(it[2:6]) for it in items]
                for it in items:
                    box = tuple(it[2:6])
                    others = [tuple(o[2:6]) for o in items if o[0] != it[0]]
                    ds = []
                    for a in ALPHAS:
                        timg = titration.titrate(img, xyxy, a)
                        cimg = tc.corrupt(timg, fam, 3, tc.seed_for(
                            tc.PARAMS_BASE, "x18t", fam, a, idx))
                        d = dprime.dprime_obs(cimg, box, others)
                        ds.append(d["d_npw"])
                    a50 = _alpha50(ds, ALPHAS, dstar)
                    d1 = ds[ALPHAS.index(1.0)]
                    pred_a = dstar / d1 if d1 > 0 else float("nan")
                    if np.isfinite(a50) and a50 > 0 and np.isfinite(pred_a) and pred_a > 0:
                        obs.append(np.log10(a50))
                        pred.append(np.log10(pred_a))
                        rows.append({"image_id": idx, "gt_id": int(it[0]),
                                     "alpha50_obs": a50, "alpha50_pred": pred_a})
            err = (np.median(np.abs(np.asarray(obs) - np.asarray(pred)))
                   if obs else float("nan"))
            rec = {"family": fam, "group": group, "n": len(obs),
                   "median_log10_error": float(err) if np.isfinite(err) else None,
                   "alphas": list(ALPHAS), "d_star": dstar,
                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            if rows:
                table.write_rows(out / f"{fam}_sev3.csv.gz", rows)
            fp.write_text(json.dumps(rec, indent=1))
            result[fam] = rec
            print(f"[x18t] {fam}: n={len(obs)} err={err:.3f} dex", flush=True)

    held_err = [result[f]["median_log10_error"] for f in HELD
                if result.get(f, {}).get("median_log10_error") is not None]
    final = "PASS" if held_err and float(np.median(held_err)) <= 0.30 else "FAIL"
    verdict.write_verdict("X18T", final, result,
                          {"max_median_log10_error": 0.30}, ["e00fix_s0"], 1, out)
    print(f"[x18t] {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
