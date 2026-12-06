#!/usr/bin/env python3
"""Fit the H1 detection law on FIT (SEEN + clean) rows only."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import h1law, ledger, paths  # noqa: E402

PRIMARY = ["e00fix_s0", "e00fix_s1", "e00fix_s2"]
SECONDARY = ["yolo12m_ir_s0", "yolo26s_ir_s0"]


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--set", choices=["primary", "secondary"], default="primary")
    ap.add_argument("--tables", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--preds-index-dir", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    models = PRIMARY if args.set == "primary" else SECONDARY

    if args.synthetic:
        print(f"SYNTHETIC H1 fit n={args.synthetic} set={args.set}")
        tbl = h1law.synthetic_table(args.synthetic, seed=11, heldout=False,
                                    model=models[0])
        params = h1law.fit_all(tbl, learned_dir=out.parent)
        meta = {"set": args.set, "models_list": [models[0]], "synthetic": True}
    else:
        if not args.tables:
            print("BLOCKED: --tables is required")
            return 4
        paths.require_locked_params()
        ledger.assert_frozen()
        idx_dir = Path(args.preds_index_dir) if args.preds_index_dir else \
            EXP / "results" / "preds_index"
        tbl = h1law.assemble_table(args.tables, models, idx_dir,
                                   families=h1law.FIT_FAMILIES)
        h1law.assert_fit_only(tbl)
        params = h1law.fit_all(tbl, learned_dir=out.parent)
        meta = {"set": args.set, "models_list": models, "tables": str(Path(args.tables).resolve()),
                "preds_index_dir": str(idx_dir.resolve()), "synthetic": False}

    import tcorrupt as tc
    params.update(meta)
    params["params_sha"] = tc.PARAMS_SHA
    try:
        params["ledger_sha"] = ledger.ledger_sha()
    except Exception:
        params["ledger_sha"] = None
    params["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    params["n_rows"] = int(len(tbl["size"]))
    out.write_text(json.dumps(_jsonable(params), indent=1))
    h = _sha(out)
    side = out.with_suffix(out.suffix + ".sha256")
    side.write_text(f"{h}  {out.name}\n")
    if out.resolve().is_relative_to(EXP.resolve()):
        subprocess.run([sys.executable, str(EXP / "scripts" / "hash_artifact.py"),
                        str(out), "--label", f"H1 {args.set} law"], check=False)
    print(f"[h1_fit] wrote {out} (n={params['n_rows']}, models={len(params['models'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
