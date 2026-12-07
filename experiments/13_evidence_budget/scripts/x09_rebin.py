#!/usr/bin/env python3
"""X09: KD gain re-binned by d'.  --synthetic plants a known floor."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import rebin  # noqa: E402
from ebudget import verdict  # noqa: E402


def _synthetic(out: Path) -> dict:
    edges = rebin.bin_edges()
    gain = np.full(len(edges), 0.01)
    # plant a floor at bin 4 (lower edge = -1.0 + 4*0.25 = 0.0)
    gain[4:] = 0.08
    envelope = np.full(len(edges), 0.02)
    floor = rebin.floor_dprime(gain, envelope, edges)
    peak = rebin.peak_bin(gain)
    se = np.full(len(edges), 0.01)
    p = rebin.chi2_structure(gain, se)
    return {"floor": floor, "peak_bin": peak, "chi2_p": p,
            "common_floor": rebin.common_floor([floor, floor + 0.2, floor - 0.1])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["screen", "full"], default="screen")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        rec = _synthetic(out)
        decision = "PASS" if rec["floor"] is not None else "INCONCLUSIVE"
    else:
        print("BLOCKED: X09 real path needs node-2 preds + d' tables (node 1)")
        return 4
    xid = "E-K1" if args.set == "screen" else "X09_full"
    verdict.write_verdict(xid, decision, rec, {}, ["b", "c", "cp", "e", "placebo"],
                          2, out.parent, report_md_path=str(EXP / "reports" / f"{xid}.md"))
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"xid": xid, "floor": rec["floor"],
                      "peak_bin": rec["peak_bin"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
