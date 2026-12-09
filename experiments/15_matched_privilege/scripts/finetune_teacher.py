#!/usr/bin/env python3
"""finetune_teacher.py — E30-deg / E10-deg fine-tune (Phase 2).

CPU smoke: ``--synthetic`` writes a DONE and exits 0.  The real path needs the
09 GFTrainer wiring + GPU; it exits 4 with a clear message until that lands.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["e30", "e10"], default="e30")
    ap.add_argument("--init", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--deg-ir-only", action="store_true")
    ap.add_argument("--rrg-lite", action="store_true")
    ap.add_argument("--convgate-lite", action="store_true")
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args()
    run = EXP / "runs" / "teachers" / args.name
    if args.synthetic:
        run.mkdir(parents=True, exist_ok=True)
        (run / "DONE").write_text("synthetic\n")
        (run / "ref_meta.json").write_text(json.dumps(
            {"synthetic": True, "base": args.base, "deg_ir_only": args.deg_ir_only},
            indent=1) + "\n")
        print(f"SYNTHETIC teacher fine-tune -> {run}")
        return 0
    print("BLOCKED: teacher fine-tune needs the 09 GFTrainer wiring + GPU (Phase 2). "
          "Use --synthetic for a CPU smoke.", file=sys.stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
