#!/usr/bin/env python3
"""Reuse or produce the full-protocol predictions for one model."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import paths  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _conditions(protocol):
    from tbench.metrics import conditions_for

    return conditions_for(protocol)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--protocol", default="full")
    ap.add_argument("--split", default="val")
    ap.add_argument("--candidate-eval", default=None)
    ap.add_argument("--candidate-preds", default=None)
    ap.add_argument("--out-index", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dataset-root", default=None)
    args = ap.parse_args()

    lock = paths.require_locked_params()
    weights = Path(args.weights)
    if not weights.exists():
        print(f"BLOCKED: missing weights {weights}")
        return 4
    wsha = sha256(weights)
    conds = _conditions(args.protocol)
    out_index = Path(args.out_index)

    ok = False
    if args.candidate_eval and args.candidate_preds:
        ce = Path(args.candidate_eval)
        cd = Path(args.candidate_preds)
        if ce.exists():
            try:
                rec = json.loads(ce.read_text())
            except Exception:
                rec = {}
            if (rec.get("params_sha") == lock.get("params_sha") and
                    rec.get("weights_sha256") == wsha and
                    all((cd / f"{c}.json").exists() for c in conds)):
                out_index.parent.mkdir(parents=True, exist_ok=True)
                out_index.write_text(json.dumps({
                    "run": args.run, "preds_dir": str(cd.resolve()),
                    "eval_json": str(ce.resolve()), "params_sha": lock.get("params_sha"),
                    "weights_sha256": wsha, "source": "11"}, indent=1))
                print(f"[ensure_preds] reused 11 cache -> {out_index}")
                ok = True

    if not ok:
        preds_dir = EXP / "results" / "preds" / args.run / paths.params8() / args.split
        eval_json = EXP / "results" / "eval" / f"{args.run}_{args.split}_{args.protocol}.json"
        cmd = [sys.executable, str(paths.EXP11 / "src" / "tbench" / "eval_corrupt.py"),
               "--weights", str(weights), "--split", args.split,
               "--protocol", args.protocol,
               "--dataset-root", str(Path(args.dataset_root) if args.dataset_root
                                     else paths.dv_root()),
               "--gt", str(paths.gt_path(args.split)),
               "--out", str(eval_json), "--run", args.run,
               "--workers", str(args.workers), "--preds-dir", str(preds_dir)]
        print("[ensure_preds] running:", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, cwd=str(REPO)).returncode
        if rc != 0:
            return rc
        out_index.parent.mkdir(parents=True, exist_ok=True)
        out_index.write_text(json.dumps({
            "run": args.run, "preds_dir": str(preds_dir.resolve()),
            "eval_json": str(eval_json.resolve()), "params_sha": lock.get("params_sha"),
            "weights_sha256": wsha, "source": "13"}, indent=1))
        print(f"[ensure_preds] wrote {out_index}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
