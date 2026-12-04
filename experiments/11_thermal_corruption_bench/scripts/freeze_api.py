#!/usr/bin/env python3
"""Freeze the tcorrupt API: write src/tcorrupt/API_FROZEN with the code SHA."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "src" / "tcorrupt" / "API_FROZEN"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"REFUSING to overwrite existing freeze file {out}")
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    out.write_text(
        f"API_VERSION={tc.API_VERSION}\n"
        f"params_sha={tc.PARAMS_SHA}\n"
        f"split_sha={tc.SPLIT_SHA}\n"
        f"commit={head}\n"
        f"frozen_utc={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
        "note=Signatures change after this point only with node 2's agreement "
        "recorded in both STATUS.md files. No git tag is created.\n")
    print(f"[freeze_api] wrote {out} (commit {head[:12]})")


if __name__ == "__main__":
    main()
