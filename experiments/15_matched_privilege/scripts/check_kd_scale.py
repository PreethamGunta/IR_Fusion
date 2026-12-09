#!/usr/bin/env python3
"""check_kd_scale.py — verify median kd_over_det in [0.05, 2] from a run's kd_log.csv."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def median_kd_over_det(run_dir: Path) -> float | None:
    p = Path(run_dir) / "kd_log.csv"
    if not p.exists():
        return None
    vals = [float(r["kd_over_det"]) for r in csv.DictReader(p.open())
            if r.get("kd_over_det")]
    return float(np.median(vals)) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    med = median_kd_over_det(Path(args.run_dir))
    rec = {"run_dir": args.run_dir, "median_kd_over_det": med,
           "in_range": bool(med is not None and 0.05 <= med <= 2.0)}
    if args.out:
        Path(args.out).write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0 if rec["in_range"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
