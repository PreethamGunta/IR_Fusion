#!/usr/bin/env python3
"""Write/verify a .sha256 sidecar and append provenance to prereg/HASHES.md."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
HASHES = EXP / "prereg" / "HASHES.md"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".sha256")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?")
    ap.add_argument("--label", default="")
    ap.add_argument("--verify", default=None)
    ap.add_argument("--append", action="store_true", default=True)
    args = ap.parse_args()

    if args.verify:
        p = Path(args.verify)
        sc = sidecar(p)
        if not p.exists() or not sc.exists():
            print(f"BLOCKED: missing {p} or {sc}", file=sys.stderr)
            return 4
        want = sc.read_text().split()[0].strip()
        got = sha256(p)
        if want != got:
            print(f"BLOCKED: sha mismatch for {p}", file=sys.stderr)
            return 4
        print(f"OK {p} {got}")
        return 0

    if not args.file:
        print("usage: hash_artifact.py FILE [--label TEXT] | --verify FILE",
              file=sys.stderr)
        return 2
    p = Path(args.file)
    if not p.exists():
        print(f"missing input {p}", file=sys.stderr)
        return 2
    h = sha256(p)
    sc = sidecar(p)
    sc.write_text(f"{h}  {p.name}\n")
    try:
        rel = str(p.resolve().relative_to(REPO))
    except ValueError:
        rel = str(p)
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    line = f"| {utc} | {rel} | {h} | {args.label} |\n"
    if not HASHES.exists():
        HASHES.parent.mkdir(parents=True, exist_ok=True)
        HASHES.write_text("| utc | path | sha256 | label |\n|---|---|---|---|\n")
    with open(HASHES, "a") as f:
        f.write(line)
    print(f"{h}  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
