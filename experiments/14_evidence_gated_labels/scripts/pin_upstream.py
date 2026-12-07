#!/usr/bin/env python3
"""Create or check the experiment-12 dirkd upstream pin."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from elabels import upstream  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.write:
        p = upstream.write_pin()
        print(f"wrote {p}")
        return 0
    upstream.check_pins(strict=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
