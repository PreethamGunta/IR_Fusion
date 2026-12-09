#!/usr/bin/env python3
"""gate_b_lite.py — Gate-B-lite probe bank (Phase 2).  --synthetic writes a JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        rec = {"id": "gate_b_lite", "synthetic": True,
               "r2": {"P3": None, "P4": None, "P5": None}}
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"SYNTHETIC gate_b_lite -> {out}")
        return 0
    print("BLOCKED: Gate-B-lite needs the E30-deg checkpoint + GPU (Phase 2). "
          "Use --synthetic.", file=__import__("sys").stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
