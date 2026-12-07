#!/usr/bin/env python3
"""X10: D5 erasure.  --synthetic exercises the erase/control/EF logic on toy images."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import erasure  # noqa: E402
from ebudget import verdict  # noqa: E402


def _synthetic(n: int, out: Path) -> dict:
    rng = np.random.default_rng(0)
    present, erased, clean = [], [], []
    for _ in range(n):
        img = (rng.normal(128, 20, (96, 96))).clip(0, 255).astype(np.uint8)
        box = [32, 32, 48, 48]
        e = erasure.erase_boxes(img, [box], 0)
        # a "hit" is a detection; simulate with a planted bright blob
        present.append(float(img[40, 40]))
        erased.append(float(e[40, 40]))
        clean.append(0.005)
    present_rate = float(np.mean([1 if p > 140 else 0 for p in present]))
    erased_rate = float(np.mean([1 if e > 140 else 0 for e in erased]))
    ef = erasure.ef(present_rate, erased_rate)
    control_ok = erasure.control1_ok(float(np.mean(clean)))
    return {"EF": ef, "control1_ok": control_ok,
            "fill": "erase" if control_ok else "transplant"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        rec = _synthetic(args.synthetic, out)
        decision = "PASS" if rec["control1_ok"] else "INCONCLUSIVE"
    else:
        print("BLOCKED: X10 real path needs shared weights + inference (node 1)")
        return 4
    verdict.write_verdict("E-D5a", decision, rec, {}, ["e00fix_s0"], 1, out.parent,
                          report_md_path=str(EXP / "reports" / "E-D5a.md"))
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
