#!/usr/bin/env python3
"""diag_d1_d4.py — eval-only diagnostics (Phase 2).  --synthetic writes a JSON."""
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
        rec = {"id": "diag_d1_d4", "synthetic": True,
               "D1": {"gap_E10_E30": 0.0}, "D2": {}, "D3": {"swap_recover": None},
               "D4": {}, "D5": {}}
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"SYNTHETIC diag -> {out}")
        return 0
    print("BLOCKED: diagnostics need GPU/data (Phase 2). Use --synthetic.",
          file=__import__("sys").stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
