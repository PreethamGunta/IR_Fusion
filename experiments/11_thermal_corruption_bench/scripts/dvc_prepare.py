#!/usr/bin/env python3
"""Prepare DroneVehicle-C as an external corrupted-IR test set (P10).

Licences are respected: this script never scrapes.  If the dataset is not
available locally and no ``--url`` is supplied, it records BLOCKED and exits 0
so the queue can continue.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "data" / "dronevehicle_c"))
    ap.add_argument("--url", default=None)
    ap.add_argument("--out", default=str(EXP / "results" / "dvc_status.json"))
    args = ap.parse_args()

    root = Path(args.root)
    status = {"dataset": "DroneVehicle-C", "root": str(root), "ready": False}
    if not root.exists() and args.url:
        root.parent.mkdir(parents=True, exist_ok=True)
        rc = subprocess.run(["curl", "-L", "--fail", "-o", str(root) + ".zip",
                             args.url]).returncode
        status["download_rc"] = rc
        if rc == 0:
            subprocess.run(["unzip", "-q", str(root) + ".zip", "-d", str(root)])
    if root.exists() and any(root.rglob("*")):
        status["ready"] = True
        status["note"] = ("Crop/GT builder is intentionally manual: the official "
                          "layout must be inspected before mapping ids.")
    else:
        status["note"] = ("BLOCKED: DroneVehicle-C is not present and no licensed "
                          "URL was supplied. Ask the user; do not scrape.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(status, indent=1))
    print(json.dumps(status, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
