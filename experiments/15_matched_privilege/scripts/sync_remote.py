#!/usr/bin/env python3
"""sync_remote.py (node 1 hook): pull node-2 exp-16 results + exp-12 refs into exp 15."""
from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EXP15 = REPO / "experiments" / "15_matched_privilege"
SHARE = Path("/home2/home/preetham_g/thermalchain_handoff")


def main() -> int:
    dst = EXP15 / "results" / "remote_n2"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for src in (SHARE / "node2" / "exp16_results", SHARE / "node2" / "exp12_refs"):
        if not src.exists():
            continue
        for p in src.rglob("*"):
            if p.is_file():
                rel = p.relative_to(SHARE / "node2")
                out = dst / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out)
                n += 1
    print(f"synced {n} node-2 files -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
