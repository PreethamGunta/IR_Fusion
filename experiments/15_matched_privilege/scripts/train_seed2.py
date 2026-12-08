#!/usr/bin/env python3
"""train_seed2.py — run seed 2 of the best YOLO12s arm from best_y12_arm.json."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
DEC = REPO / "experiments" / "15_matched_privilege" / "results" / "decide"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", default=str(REPO / "experiments" / "16_privilege_ladder"))
    args = ap.parse_args()
    j = DEC / "best_y12_arm.json"
    if not j.exists():
        print("BLOCKED: best_y12_arm.json missing", file=sys.stderr)
        return 4
    arm = json.loads(j.read_text()).get("arm")
    if not arm:
        print("BLOCKED: no arm id", file=sys.stderr)
        return 4
    cmd = [sys.executable, str(EXP / "scripts" / "train_arm.py"), "--arm", arm,
           "--seed", "2", "--epochs", "60", "--exp-dir", args.exp_dir]
    print("running", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
