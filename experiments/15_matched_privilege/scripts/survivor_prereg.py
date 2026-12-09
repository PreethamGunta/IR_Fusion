#!/usr/bin/env python3
"""survivor_prereg.py (sv_prereg): hash SURVIVOR_AB_RULES.md into HASHES.md once."""
from __future__ import annotations

import hashlib
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
RULES = EXP / "prereg/SURVIVOR_AB_RULES.md"
HASHES = EXP / "prereg/HASHES.md"


def main() -> int:
    if not RULES.exists():
        print(f"BLOCKED: missing {RULES}")
        return 4
    sha = hashlib.sha256(RULES.read_bytes()).hexdigest()
    line = f"{sha}  experiments/15_matched_privilege/prereg/SURVIVOR_AB_RULES.md"
    if HASHES.exists() and "SURVIVOR_AB_RULES.md" in HASHES.read_text():
        if line in HASHES.read_text():
            print("already hashed")
            return 0
        print("BLOCKED: SURVIVOR_AB_RULES.md already hashed with a different hash")
        return 4
    with open(HASHES, "a") as f:
        f.write(line + "\n")
    (EXP / "logs").mkdir(exist_ok=True)
    (EXP / "logs/survivor_prereg_done").write_text(sha + "\n")
    print(f"hashed {sha[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
