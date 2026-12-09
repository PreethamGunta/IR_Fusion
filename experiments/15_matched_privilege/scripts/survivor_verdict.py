#!/usr/bin/env python3
"""survivor_verdict.py — combine verdict_A + verdict_B (information only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", default=str(EXP / "results/survivor/A"))
    ap.add_argument("--b-dir", default=str(EXP / "results/survivor/B"))
    ap.add_argument("--out", default=str(EXP / "results/survivor/verdict.json"))
    args = ap.parse_args()
    va = va_p = vb = None
    pa = Path(args.a_dir) / "verdict_A.json"
    pb = Path(args.b_dir) / "verdict_B.json"
    if pa.exists():
        va = json.loads(pa.read_text())
    if pb.exists():
        vb = json.loads(pb.read_text())
    rules = EXP / "prereg/SURVIVOR_AB_RULES.md"
    sha = _sha(rules) if rules.exists() else None
    try:
        git = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                      text=True).strip()
    except Exception:
        git = "unknown"
    rec = {"A": (va or {}).get("verdict", "PENDING"),
           "B": (vb or {}).get("verdict", "PENDING"),
           "provisional": bool((va or {}).get("provisional", True) or (vb or {}).get("provisional", True)),
           "key_numbers": {"A": va, "B": vb}, "git_sha": git, "prereg_sha256": sha}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    rep = EXP / "reports/survivor_AB.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("# Survivor A/B\n\n" + json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"A": rec["A"], "B": rec["B"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
