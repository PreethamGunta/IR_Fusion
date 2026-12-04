#!/usr/bin/env python3
"""Record ``t_kd`` from the 9-channel fused-teacher smoke run.

The reference is 3.6 min per epoch (fused teacher, 9-channel view, A100).
Writes ``t_kd_s`` and ``t_kd_over_reference`` into ``logs/timing.json`` without
touching the existing GPU/r fields.

    python scripts/record_kd_timing.py --run smoke_c_e2
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REFERENCE_S = 3.6 * 60.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="smoke_c_e2")
    ap.add_argument("--reference-s", type=float, default=REFERENCE_S)
    args = ap.parse_args()

    csv_path = EXP / "runs" / args.run / "results.csv"
    if not csv_path.exists():
        raise SystemExit(f"missing {csv_path}; run the 9-channel smoke first")
    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        raise SystemExit(f"{csv_path} has no epochs")
    if len(rows) >= 2:
        t_kd = float(rows[1]["time"]) - float(rows[0]["time"])
    else:
        t_kd = float(rows[0]["time"])
    path = EXP / "logs" / "timing.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update({"t_kd_s": t_kd,
                 "t_kd_over_reference": t_kd / float(args.reference_s),
                 "t_kd_run": args.run,
                 "t_kd_reference_s": float(args.reference_s),
                 "t_kd_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    path.write_text(json.dumps(data, indent=1) + "\n")
    print(f"[kd_timing] {args.run}: t_kd={t_kd:.1f}s "
          f"({t_kd / args.reference_s:.3f} x A100 reference)")


if __name__ == "__main__":
    main()
