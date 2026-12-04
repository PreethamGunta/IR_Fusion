#!/usr/bin/env python3
"""Hierarchical paired bootstrap over seeds and images (node 1 owns this).

The per-image COCO matching is cached once per (arm, seed, condition) with the
09 ``paired_bootstrap.cache_model``; every resample then recomputes the exact
101-point AP from the cached TP flags.  A drift check against a full
pycocotools evaluation (5e-3) aborts on any disagreement.

Manifest schema::

    {"gt": "/abs/gt.json",
     "conditions": ["fam:D1_netd:sev:1", ...],
     "arms": {"a": {"0": {"<cond>": "<preds.json>"}, "1": {...}}, ...},
     "contrasts": [{"name": "(b)-(a)", "A": "b", "B": "a"}, ...]}

Power diagnostics (A3) are emitted for every contrast: per-seed deltas, the
seed SD of each arm, the paired correlation and the MDE at 5 seeds.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
for p in (str(EXP / "src"), str(EXP09 / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.coco_eval import evaluate  # noqa: E402


def _load_09_bootstrap():
    path = EXP09 / "scripts" / "paired_bootstrap.py"
    spec = importlib.util.spec_from_file_location("pb09", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


PB = _load_09_bootstrap()


def _load_caches(manifest: dict):
    gt = json.loads(Path(manifest["gt"]).read_text())
    coco, gt_path = PB.load_coco(gt)
    conds = list(manifest["conditions"])
    caches: dict[str, dict[str, dict]] = {}
    for arm, seeds in manifest["arms"].items():
        caches[arm] = {}
        for seed, per_cond in seeds.items():
            caches[arm][seed] = {}
            for cond in conds:
                p = per_cond.get(cond)
                if p is None:
                    raise SystemExit(f"missing preds: arm={arm} seed={seed} cond={cond}")
                preds = json.loads(Path(p).read_text())
                cache = PB.cache_model(coco, preds, max_det=100)
                ref = evaluate(gt, preds, conf=0.001, max_det=100)
                drift = abs(cache["full_ap"] - ref["AP"])
                if drift > 5e-3:
                    raise SystemExit(
                        f"bootstrap drift {drift:.2e} > 5e-3 for {arm}/{seed}/{cond}")
                caches[arm][seed][cond] = cache
    return gt, coco, gt_path, conds, caches


def _arm_mean_ap(caches: dict, conds: list[str], seed_idx: np.ndarray,
                 counts: np.ndarray) -> float:
    vals = []
    for si in seed_idx:
        seed = list(caches)[int(si)]
        per = [PB.ap_from_cache(caches[seed][c], counts)[0] for c in conds]
        vals.append(float(np.mean(per)))
    return float(np.mean(vals))


def _subset_counts(n: int, idx: np.ndarray) -> np.ndarray:
    return np.bincount(idx, minlength=n).astype(np.float64)


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj.tolist()


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tost-margin", type=float, default=0.005)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    gt, coco, gt_path, conds, caches = _load_caches(manifest)
    n_img = len(gt["images"])
    rng = np.random.default_rng(args.seed)

    results = {}
    pvals = []
    names = []
    all_idx = np.arange(n_img)
    for contrast in manifest["contrasts"]:
        name, A, B = contrast["name"], contrast["A"], contrast["B"]
        seeds = sorted(set(caches[A]) & set(caches[B]), key=int)
        if not seeds:
            raise SystemExit(f"contrast {name}: no shared seeds")
        cA = {s: caches[A][s] for s in seeds}
        cB = {s: caches[B][s] for s in seeds}
        deltas = np.empty(args.n_boot, dtype=np.float64)
        for b in range(args.n_boot):
            si = rng.integers(0, len(seeds), size=len(seeds))
            ii = rng.integers(0, n_img, size=n_img)
            counts = _subset_counts(n_img, ii)
            deltas[b] = (_arm_mean_ap(cA, conds, si, counts)
                         - _arm_mean_ap(cB, conds, si, counts))
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        p_gt0 = float(np.mean(deltas <= 0.0))   # one-sided p for a positive gain
        p_two = float(min(1.0, 2.0 * min(p_gt0, 1.0 - p_gt0)))

        # A3 power diagnostics from the observed per-seed means.
        seed_A = np.array([_arm_mean_ap({s: cA[s]}, conds, np.array([0]),
                                        np.ones(n_img)) for s in seeds])
        seed_B = np.array([_arm_mean_ap({s: cB[s]}, conds, np.array([0]),
                                        np.ones(n_img)) for s in seeds])
        sd_A = float(np.std(seed_A, ddof=1)) if len(seeds) > 1 else float("nan")
        sd_B = float(np.std(seed_B, ddof=1)) if len(seeds) > 1 else float("nan")
        d = seed_A - seed_B
        sd_diff = float(np.std(d, ddof=1)) if len(seeds) > 1 else float("nan")
        mde5 = (2.8 * sd_diff / np.sqrt(5)) if np.isfinite(sd_diff) else float("nan")
        p_low = float(np.mean(deltas <= -args.tost_margin))
        p_high = float(np.mean(deltas >= args.tost_margin))
        tost_p = max(p_low, p_high)
        results[name] = {
            "mean": float(deltas.mean()),
            "sd": float(deltas.std(ddof=1)),
            "ci95": [float(lo), float(hi)],
            "p_gt0": p_gt0,
            "p_two_sided": p_two,
            "n_boot": args.n_boot,
            "n_seeds": len(seeds),
            "seeds": seeds,
            "per_seed_A": seed_A.tolist(),
            "per_seed_B": seed_B.tolist(),
            "sd_A": sd_A,
            "sd_B": sd_B,
            "sd_diff": sd_diff,
            "pairing_r": _pearson(seed_A, seed_B),
            "MDE_5seeds": mde5,
            "tost": {"margin": args.tost_margin, "p": tost_p,
                     "equivalent": bool(tost_p < 0.05)},
        }
        pvals.append(p_two)
        names.append(name)

    adj = _holm(pvals)
    for n, a in zip(names, adj):
        results[n]["p_holm"] = a
    out = {"n_images": n_img, "conditions": conds, "n_boot": args.n_boot,
           "seed": args.seed, "contrasts": results,
           "holm_order": names}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    for n, r in results.items():
        print(f"[hier] {n:18s} {r['mean']:+.4f} "
              f"[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}] "
              f"p2={r['p_two_sided']:.4f} p_holm={r['p_holm']:.4f} "
              f"MDE5={r['MDE_5seeds']:.4f} r={r['pairing_r']:.2f}")
    print(f"[hier] wrote {args.out}")


if __name__ == "__main__":
    main()
