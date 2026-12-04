#!/usr/bin/env python3
"""Copy a finished node-1 checkpoint to $HANDOFF/node1/ with a hash log."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--dest-root", default=os.environ.get(
        "HANDOFF", "/home2/home/preetham_g/thermalchain_handoff"))
    args = ap.parse_args()

    run = Path(args.run)
    if not run.is_absolute():
        run = EXP / run
    name = args.name or run.name
    dest = Path(args.dest_root) / "node1" / name
    dest.mkdir(parents=True, exist_ok=True)
    log = Path(args.dest_root) / "node1" / "HANDOFF.md"
    files = [run / "weights" / "best.pt", run / "ref_meta.json",
             run / "code_state.json"]
    lines = [f"\n## {name} ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})",
             f"source: `{run}`"]
    for src in files:
        if not src.exists():
            lines.append(f"- missing: `{src}`")
            continue
        dst = dest / src.name
        if dst.exists() and sha256(dst) != sha256(src):
            raise SystemExit(f"REFUSING to overwrite different {dst}; ask the user")
        shutil.copy2(src, dst)
        digest = sha256(dst)
        lines.append(f"- `{dst.name}` sha256 `{digest}`")
    with open(log, "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
