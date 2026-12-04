#!/usr/bin/env python3
"""Write a LOCK for a ThermalChain evaluation (refuses to overwrite)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--protocol", default="full")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--selection-metric", default="val_mixed_seen_val_AP")
    ap.add_argument("--selection-value", type=float, required=True)
    ap.add_argument("--prereg", action="append", default=[])
    ap.add_argument("--ref-lock", default=None)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.exists():
        raise SystemExit(f"missing checkpoint {weights}")
    if args.out:
        out = Path(args.out)
    elif args.results_dir:
        out = Path(args.results_dir) / f"LOCK_{args.exp}.json"
    else:
        out = EXP / "results" / f"LOCK_{args.exp}.json"
    if out.exists():
        raise SystemExit(f"REFUSING to overwrite existing LOCK {out}")

    run_dir = Path(args.run_dir) if args.run_dir else weights.parent.parent
    ref_meta = run_dir / "ref_meta.json"
    lock = {
        "exp": args.exp,
        "weights": str(weights.resolve()),
        "weights_sha256": sha256(weights),
        "run_dir": str(run_dir.resolve()),
        "ref_meta": str(ref_meta.resolve()) if ref_meta.exists() else None,
        "ref_meta_sha256": sha256(ref_meta) if ref_meta.exists() else None,
        "params_sha": tc.PARAMS_SHA,
        "split_sha": tc.SPLIT_SHA,
        "split": args.split,
        "prereg_sha256": {str(Path(p)): sha256(Path(p)) for p in args.prereg},
        "protocol": args.protocol,
        "protocols": [p.strip() for p in str(args.protocol).split(",") if p.strip()],
        "seeds": [int(s) for s in str(args.seeds).split(",") if s.strip()],
        "selection_metric": args.selection_metric,
        "selection_value": float(args.selection_value),
        "ref_lock": args.ref_lock,
        "git_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "api_version": tc.API_VERSION,
    }
    if args.ref_lock:
        rl = json.loads(Path(args.ref_lock).read_text())
        lock["ref_lock_sha256"] = sha256(Path(args.ref_lock))
        lock["ref_lock_exp"] = rl.get("exp")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lock, indent=1))
    print(f"[make_lock_tc] wrote {out}")


if __name__ == "__main__":
    main()
