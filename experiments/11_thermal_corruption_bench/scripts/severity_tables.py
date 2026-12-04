#!/usr/bin/env python3
"""Monte-Carlo severity tables: PSNR / SSIM / CTR / HF retention per operator."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402
from tcorrupt.calibrate import measure  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=str(EXP09 / "data" / "dronevehicle_v2" / "yolo"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default=str(EXP / "results" / "severity_tables.json"))
    args = ap.parse_args()

    root = Path(args.dataset_root)
    imgs = sorted((root / "ir" / "images" / args.split).glob("*.jpg"))[:args.limit]
    rows = []
    for fam in tc.FAMILIES:
        for sev in tc.SEVERITIES:
            vals = {"psnr": [], "ssim": [], "ctr": [], "hf_retention": []}
            for k, p in enumerate(imgs):
                g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                boxes = None
                if fam in tc.BOX_AWARE:
                    # Deterministic placebo boxes (GT parsing is not needed here).
                    h, w = g.shape
                    boxes = [[0.2 * w, 0.2 * h, 0.6 * w, 0.6 * h]]
                out = tc.corrupt(g, fam, sev,
                                 tc.seed_for(tc.PARAMS_BASE, fam, sev, p.stem),
                                 boxes_xyxy=boxes)
                m = measure(g, out)
                for k2 in vals:
                    vals[k2].append(m[k2])
            row = {"family": fam, "severity": sev,
                   "stage": tc.STAGES[fam], "n": len(imgs)}
            for k2, v in vals.items():
                row[k2 + "_median"] = float(np.nanmedian(v))
            rows.append(row)
            print(f"[severity] {fam:16s} L{sev} PSNR {row['psnr_median']:.2f} "
                  f"SSIM {row['ssim_median']:.3f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    csv_path = out.with_suffix(".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[severity] wrote {out} and {csv_path}")


if __name__ == "__main__":
    main()
