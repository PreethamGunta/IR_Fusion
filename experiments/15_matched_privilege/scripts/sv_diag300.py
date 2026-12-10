#!/usr/bin/env python3
"""sv_diag300.py — diagnostic (not decisive): y26_s0 clean nms-head AP at max_det=300.

Reads the sv_a0 nms clean preds and re-evaluates with max_det=300 (harness primary
is 100).  Writes results/survivor/A/diag300.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(REPO / "experiments/09_graph_fusion/src"))

from eval.coco_eval import evaluate  # noqa: E402


def main() -> int:
    preds_dir = EXP / "results/survivor/A/preds/yolo26s_ir_s0_nms/val"
    gt_path = REPO / "experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json"
    pf = preds_dir / "clean.json"
    if not pf.exists():
        print(f"BLOCKED: missing {pf}")
        return 4
    gt = json.loads(gt_path.read_text())
    preds = json.loads(pf.read_text())
    rec = {"model": "y26_s0", "head": "nms", "protocol": "clean",
           "AP_maxdet100": float(evaluate(gt, preds, conf=0.001, max_det=100)["AP"]),
           "AP_maxdet300": float(evaluate(gt, preds, conf=0.001, max_det=300)["AP"])}
    out = EXP / "results/survivor/A/diag300.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
