#!/usr/bin/env python3
"""X07 reach set: how much of E14's reach over E00-fixed is covered by IR-only models."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))


def _hits(preds, gt, fppi=0.1, iou=0.5) -> set:
    from ebudget.outcomes import hits_table
    rows = hits_table(gt, preds, fppi=(fppi,), iou_thr=iou)
    return {r["gt_id"] for r in rows if r["hit"]}


def _synthetic(out: Path) -> dict:
    rng = np.random.default_rng(0)
    n = 20000
    e14 = set(rng.choice(n, size=1200, replace=False).tolist())
    e00 = set(rng.choice(n, size=800, replace=False).tolist())
    others = [set(rng.choice(n, size=900, replace=False).tolist()) for _ in range(8)]
    G = e14 - e00
    R = set().union(*others) | (e00 - set(rng.choice(list(e00), 100, replace=False)))
    irf = len(G & R) / max(len(G), 1)
    seed_null = len(set(rng.choice(n, 200, replace=False).tolist()) - e00)
    return {"irf": irf, "G": len(G), "seed_null": seed_null,
            "misnamed": float(rng.random())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--e14-preds", default=None)
    ap.add_argument("--gt", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        rec = _synthetic(out)
    else:
        if not (args.e14_preds and args.gt):
            print("need --e14-preds --gt (or --synthetic N)")
            return 2
        gt = json.loads(Path(args.gt).read_text())
        e14 = json.loads(Path(args.e14_preds).read_text())
        G = _hits(e14, gt)  # (full reach analysis is the node-1 script's job)
        rec = {"G": len(G), "note": "full X07 reach needs the IR-only preds index"}
    rec["id"] = "X07"
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
