#!/usr/bin/env python3
"""X15: ID-C classification images.  --synthetic plants a template in a linear observer."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import cimage, verdict  # noqa: E402


def _synthetic(out: Path, trials: int) -> dict:
    rng = np.random.default_rng(0)
    d = 64
    w_true = rng.normal(0, 1, d * d)
    X = rng.normal(0, 1, (trials, d * d))
    y = X @ w_true + rng.normal(0, 0.1, trials)
    a = cimage.ridge_alpha_cv(X, y)
    w = cimage.ridge_ci(X, y, a)
    m = cimage.metrics(w, w_true, w_true)
    return {"alpha": a, "cos_ci_w": m["cos_ci_w"], "hot10_energy": m["hot10_energy"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--trials", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        rec = _synthetic(out, args.trials)
        go = rec["cos_ci_w"] >= 0.5
    else:
        print("BLOCKED: X15 real path needs model inference (node 1)")
        return 4
    rec["id"] = "E-C1"
    out.write_text(json.dumps(rec, indent=1) + "\n")
    if go and "pilot" in str(out):
        (out.parent / "GO").write_text("go\n")
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
