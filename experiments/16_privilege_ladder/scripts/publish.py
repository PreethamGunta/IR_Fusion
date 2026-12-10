#!/usr/bin/env python3
"""publish.py --exp 16 (node 2 hook): copy new eval JSONs + ref_meta to the handoff."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EXP16 = REPO / "experiments" / "16_privilege_ladder"
SHARE = Path("/home2/home/preetham_g/thermalchain_handoff")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="16")
    args = ap.parse_args()
    del args
    dest = SHARE / "node2" / "exp16_results"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted((EXP16 / "results" / "eval").glob("*.json")):
        shutil.copy2(p, dest / p.name)
        n += 1
    for m in sorted((EXP16 / "runs").glob("*/ref_meta.json")):
        d = dest / "ref_meta" / m.parent.name
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(m, d / "ref_meta.json")
        n += 1
    for p in dest.rglob("*"):
        try:
            p.chmod(0o644 if p.is_file() else 0o755)
        except OSError:
            pass
    print(f"published {n} files -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
