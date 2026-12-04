#!/usr/bin/env python3
"""Compute r and t_cond_val from the day-0 artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing-run", default=str(EXP / "runs" / "timing_e00"))
    ap.add_argument("--val-json", default=str(EXP / "results" / "eval" / "e00_ir_val_clean.json"))
    ap.add_argument("--out", default=str(EXP / "results" / "timing.json"))
    args = ap.parse_args()

    rows = list(csv.DictReader(open(Path(args.timing_run) / "results.csv")))
    times = [float(r["time"]) for r in rows]
    epochs = [int(float(r["epoch"])) for r in rows]
    if len(times) >= 2:
        t_epoch_s = (times[-1] - times[-2]) / max(1, epochs[-1] - epochs[-2])
    else:
        t_epoch_s = times[-1] / max(1, epochs[-1])
    t_node_min = t_epoch_s / 60.0
    r = t_node_min / 2.4

    t_cond_val = None
    vp = Path(args.val_json)
    if vp.exists():
        d = json.loads(vp.read_text())
        if "wall_s" in d:
            t_cond_val = float(d["wall_s"]) / 60.0
    out = {"n_epochs": len(rows), "epoch_times_s": times,
           "t_epoch_s": t_epoch_s, "t_epoch_min": t_node_min,
           "r": r, "t_cond_val_min": t_cond_val,
           "expected_r_band": [1.1, 1.4] if t_node_min < 999 else None}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
