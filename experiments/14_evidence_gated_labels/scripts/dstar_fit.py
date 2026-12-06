#!/usr/bin/env python3
"""Fit d* from the E00-fixed 2AFC curve (H3 pre-registered rule).

Reads a CSV with header ``d_fast,pc`` and writes ``d_star_fast.json`` plus its
``.sha256`` sidecar.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from egate.dstar import dstar_from_2afc, write_dstar  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--2afc", dest="twoafc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args()

    if args.synthetic:
        rows = [(0.0, 0.55), (2.0, 0.70), (4.0, 0.85)]
    else:
        rows = []
        with open(args.twoafc, newline="") as f:
            for r in csv.DictReader(f):
                rows.append((float(r["d_fast"]), float(r["pc"])))
    d, fb = dstar_from_2afc(rows)
    out = write_dstar(args.out, d, fb, meta={"2afc": str(args.twoafc),
                                             "n": len(rows)})
    print(f"d_star_fast={d:.4f} fallback={fb} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
