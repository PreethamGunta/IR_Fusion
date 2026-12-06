#!/usr/bin/env python3
"""Copy a run's weights/provenance (or a preds dir) to the shared handoff."""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _share(arg):
    s = arg or os.environ.get("SHARE")
    if not s:
        print("BLOCKED: SHARE is unset (pass --share or export SHARE)")
        return None
    return Path(s)


def _chmod(path: Path, is_dir=False):
    try:
        os.chmod(path, 0o755 if is_dir else 0o644)
    except OSError:
        pass


def _log(share: Path, node: str, msg: str):
    p = share / node / "HANDOFF_LOG.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text("# handoff log\n\n| utc | message |\n|---|---|\n")
    with open(p, "a") as f:
        f.write(f"| {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} | {msg} |\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None)
    ap.add_argument("--preds", default=None)
    ap.add_argument("--eval-json", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--dest-name", required=True)
    ap.add_argument("--node", choices=["node1", "node2"], default="node1")
    ap.add_argument("--share", default=None)
    args = ap.parse_args()
    share = _share(args.share)
    if share is None:
        return 4

    if args.file:
        src = Path(args.file)
        if not src.exists():
            print(f"BLOCKED: file missing {src}")
            return 4
        dest = share / args.node / args.dest_name
        dest.mkdir(parents=True, exist_ok=True)
        _chmod(dest, True)
        shutil.copy2(src, dest / src.name)
        _chmod(dest / src.name)
        side = Path(str(src) + ".sha256")
        if side.exists():
            shutil.copy2(side, dest / side.name)
            _chmod(dest / side.name)
        _log(share, args.node, f"file {args.dest_name}/{src.name} copied")
        print(f"copied file -> {dest}")
        return 0

    if args.preds:
        src = Path(args.preds)
        if not src.is_dir():
            print(f"BLOCKED: preds dir missing {src}")
            return 4
        dest = share / args.node / "preds" / args.dest_name / "val"
        dest.mkdir(parents=True, exist_ok=True)
        _chmod(dest.parent, True)
        _chmod(dest, True)
        for p in sorted(src.glob("*.json")):
            shutil.copy2(p, dest / p.name)
            _chmod(dest / p.name)
        if args.eval_json and Path(args.eval_json).exists():
            shutil.copy2(args.eval_json, dest / "eval.json")
            _chmod(dest / "eval.json")
        (dest / "COPIED").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                   time.gmtime()) + "\n")
        _chmod(dest / "COPIED")
        _log(share, args.node, f"preds {args.dest_name} copied")
        print(f"copied preds -> {dest}")
        return 0

    if not args.src:
        print("usage: share_handoff.py --src RUN_DIR | --preds DIR | --file PATH",
              file=sys.stderr)
        return 2
    src = Path(args.src)
    weights = src / "weights" / "best.pt"
    if not weights.exists():
        print(f"BLOCKED: missing {weights}")
        return 4
    dest = share / args.node / args.dest_name
    dw = dest / "weights" / "best.pt"
    sha = sha256(weights)
    if dw.exists():
        if sha256(dw) != sha:
            print(f"BLOCKED: {dw} exists with a different sha (never overwrite)")
            return 4
        print(f"already present, identical: {dw}")
    else:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, dw)
        _chmod(dw)
    for name in ("ref_meta.json", "code_state.json", "args.yaml", "results.csv"):
        p = src / name
        if p.exists():
            shutil.copy2(p, dest / name)
            _chmod(dest / name)
    _chmod(dest, True)
    _chmod(dest / "weights", True)
    sums = [f"{sha}  weights/best.pt"]
    for name in ("ref_meta.json", "code_state.json", "args.yaml", "results.csv"):
        p = dest / name
        if p.exists():
            sums.append(f"{sha256(p)}  {name}")
    (dest / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    _chmod(dest / "SHA256SUMS")
    (dest / "READY").write_text(
        f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n{sha}\n")
    _chmod(dest / "READY")
    _log(share, args.node, f"{args.dest_name} ready sha={sha[:12]}")
    print(f"shared {args.dest_name} -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
