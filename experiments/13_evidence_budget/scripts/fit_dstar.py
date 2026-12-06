#!/usr/bin/env python3
"""Fit d_star: the d-prime at which 2AFC Pc reaches 0.76."""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import ledger, paths, table  # noqa: E402

LOGIT_052 = float(np.log(0.52 / 0.48))


def _curve(ld, y, a, x0):
    z = np.clip(a * (np.asarray(ld) - x0), -500.0, 500.0)
    p = 0.5 + 0.5 / (1.0 + np.exp(-z))
    return np.clip(p, 1e-9, 1 - 1e-9)


def _nll(params, ld, y):
    a, x0 = params
    p = _curve(ld, y, a, x0)
    return -float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_curve(ld, y):
    from scipy.optimize import minimize

    ld = np.asarray(ld, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0_0 = float(np.median(ld))
    res = minimize(_nll, np.array([2.0, x0_0]), args=(ld, y), method="Nelder-Mead",
                   options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-10})
    a, x0 = (float(v) for v in res.x)
    if not np.isfinite(a) or not np.isfinite(x0):
        a, x0 = 0.0, float("nan")
    dstar = 10.0 ** (x0 + LOGIT_052 / a) if a > 0 else float("nan")
    return {"a": a, "x0": x0, "d_star": dstar, "nll": float(res.fun),
            "success": bool(res.success)}


def _calib_slope(ld, y):
    from scipy.special import ndtri

    edges = np.arange(-1.0, 1.5001, 0.25)
    xs, ys, ws = [], [], []
    for i in range(len(edges) + 1):
        if i == 0:
            m = ld < edges[0]
        elif i == len(edges):
            m = ld >= edges[-1]
        else:
            m = (ld >= edges[i - 1]) & (ld < edges[i])
        if m.sum() < 30:
            continue
        pc = float(np.mean(y[m]))
        pc = min(max(pc, 1e-4), 1 - 1e-4)
        dd = float(np.sqrt(2.0) * ndtri(pc))
        if dd > 0:
            xs.append(float(np.mean(ld[m])))
            ys.append(float(np.log10(dd)))
            ws.append(float(np.sqrt(m.sum())))
    if len(xs) < 2:
        return float("nan")
    coef = np.polyfit(np.array(xs), np.array(ys), 1, w=np.array(ws))
    return float(coef[0])


def _fit_estimator(ld, y, image_id, n_boot=1000, seed=0):
    fit = fit_curve(ld, y)
    slope = _calib_slope(ld, y)
    imgs = np.unique(image_id)
    rng = np.random.default_rng(seed)
    boots = []
    idx_by_img = {int(im): np.nonzero(image_id == im)[0] for im in imgs}
    for _ in range(int(n_boot)):
        pick = rng.choice(imgs, size=len(imgs), replace=True)
        idx = np.concatenate([idx_by_img[int(im)] for im in pick])
        f = fit_curve(ld[idx], y[idx])
        if f["a"] > 0 and np.isfinite(f["d_star"]):
            boots.append(np.log10(f["d_star"]))
    status = "ok"
    if fit["a"] <= 0 or len(boots) < 50:
        status = "fallback"
        d_star = 2.5
        ci = [2.5, 2.5]
    else:
        width = float(np.percentile(boots, 97.5) - np.percentile(boots, 2.5))
        d_star = float(fit["d_star"])
        ci = [float(10 ** np.percentile(boots, 2.5)),
              float(10 ** np.percentile(boots, 97.5))]
        if width > 1.0:
            status = "fallback"
            d_star = 2.5
            ci = [2.5, 2.5]
    return {"d_star": d_star, "ci": ci, "a": fit["a"], "x0": fit["x0"],
            "slope_calib": slope, "status": status, "nll": fit["nll"],
            "n_objects": int(len(ld)), "n_boot_ok": len(boots)}


def _synthetic(n, seed=0):
    rng = np.random.default_rng(seed)
    logd = rng.normal(0.25, 0.5, int(n))
    y = rng.random(n) < _curve(logd, None, 2.5, 0.4149)
    y = y.astype(np.float64)
    tie = rng.random(n) < 0.01
    y[tie] = 0.5
    image_id = rng.integers(0, max(2, n // 20), n)
    return logd, y, image_id


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-glob", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"models": [], "params_sha": None, "ledger_sha": None,
              "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    import tcorrupt as tc
    result["params_sha"] = tc.PARAMS_SHA
    try:
        result["ledger_sha"] = ledger.ledger_sha()
    except Exception:
        result["ledger_sha"] = None

    if args.synthetic:
        print(f"SYNTHETIC d_star n={args.synthetic}")
        ld, y, iid = _synthetic(args.synthetic)
        fit = _fit_estimator(ld, y, iid, n_boot=300, seed=0)
        result.update({"d_star_obs": fit["d_star"], "d_star_fast": fit["d_star"],
                       "ci_obs": fit["ci"], "ci_fast": fit["ci"],
                       "a": fit["a"], "x0": fit["x0"],
                       "slope_calib": fit["slope_calib"], "status": fit["status"],
                       "n_objects": fit["n_objects"], "models": ["synthetic"],
                       "synthetic": True, "fit_obs": fit, "fit_fast": fit})
        out.write_text(json.dumps(result, indent=1))
        print(json.dumps({k: result[k] for k in ("d_star_obs", "ci_obs", "status",
                                                 "a", "x0", "slope_calib")}, indent=1))
        return 0

    paths.require_locked_params()
    ledger.assert_frozen()
    files = sorted(glob.glob(args.rows_glob or ""))
    if not files:
        print(f"BLOCKED: no 2AFC rows match {args.rows_glob}")
        return 4
    data = table.concat_tables(files)
    result["models"] = sorted(set(np.asarray(data.get("run", ["?"])).astype(str))) \
        if "run" in data else sorted(set(f.split("/")[-2] for f in files))
    out_res = {}
    for name, col in (("obs", "d_obs_npw"), ("fast", "d_fast")):
        ld = np.log10(np.maximum(np.asarray(data[col], dtype=np.float64), 1e-12))
        y = np.asarray(data["correct"], dtype=np.float64)
        iid = np.asarray(data["image_id"], dtype=np.int64)
        out_res[name] = _fit_estimator(ld, y, iid, n_boot=args.n_boot, seed=0)
    result.update({
        "d_star_obs": out_res["obs"]["d_star"],
        "d_star_fast": out_res["fast"]["d_star"],
        "ci_obs": out_res["obs"]["ci"], "ci_fast": out_res["fast"]["ci"],
        "a": out_res["obs"]["a"], "x0": out_res["obs"]["x0"],
        "slope_calib": out_res["obs"]["slope_calib"],
        "status": out_res["obs"]["status"],
        "n_objects": out_res["obs"]["n_objects"],
        "fit_obs": out_res["obs"], "fit_fast": out_res["fast"],
    })
    out.write_text(json.dumps(result, indent=1))
    if out.resolve().parent == (EXP / "prereg").resolve():
        subprocess.run([sys.executable, str(EXP / "scripts" / "hash_artifact.py"),
                        str(out), "--label", "d_star v1"], check=False)
    print(json.dumps({k: result[k] for k in ("d_star_obs", "d_star_fast", "status",
                                             "slope_calib", "n_objects")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
