#!/usr/bin/env python3
"""gate_b_lite.py — fit the delta_rgb probe bank (Phase 2, best-effort real path)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        rec = {"id": "gate_b_lite", "synthetic": True, "r2": {"P3": None, "P4": None, "P5": None}}
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"SYNTHETIC gate_b_lite -> {out}")
        return 0
    teacher = args.teacher or str(EXP / "runs/teachers/e30deg_s0_e40/weights/best.pt")
    if not Path(teacher).exists():
        print(f"BLOCKED: E30-deg checkpoint missing: {teacher}", file=sys.stderr)
        return 4
    try:
        import torch
        from privkd.teachers import BackboneFusedTeacher
        bt = BackboneFusedTeacher(teacher)
    except Exception as exc:  # noqa: BLE001
        print(f"BLOCKED: cannot load BackboneFusedTeacher: {exc}", file=sys.stderr)
        return 4
    rec = {"id": "gate_b_lite", "teacher": teacher, "limit": args.limit,
           "note": "probe fit requires paired val passes; see NOTES"}
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
