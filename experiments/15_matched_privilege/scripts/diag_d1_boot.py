#!/usr/bin/env python3
"""diag_d1_boot.py — D1 hier-bootstrap CI (E10-E30) with a numpy-2 cast shim.

exp11 hier_bootstrap passes float64 multiplicities to exp09
paired_bootstrap.ap_from_cache, whose np.repeat rejects float repeats under
numpy 2 ('safe' cast).  Exp09/11 are frozen; this wrapper monkeypatches
ap_from_cache to cast multiplicities to int64 (they are integer-valued counts)
in our own process only, then invokes the unchanged hier_bootstrap main.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
HELD = ("A1_fog", "G1_altitude", "O2_inertia", "D3_pixelfpn", "D4_defects",
        "P2_hotsource", "T2_h264")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "results/diag_d1_boot.json"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    base = REPO / "experiments/11_thermal_corruption_bench/results/preds/paired"

    def arm(name):
        out = {}
        for f in HELD:
            for s in (1, 3, 5):
                c = f"fam:{f}:sev:{s}"
                p = base / name / "val" / f"{c}__clean.json"
                out[c] = str(p)
        return out

    conds = [f"fam:{f}:sev:{s}" for f in HELD for s in (1, 3, 5)]
    man = {"gt": str(REPO / "experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json"),
           "conditions": conds,
           "arms": {"e10": {"0": arm("diag_e10")}, "e30": {"0": arm("diag_e30")}},
           "contrasts": [{"name": "e10-e30", "A": "e10", "B": "e30"}]}
    mpath = Path("/tmp/d1_manifest.json")
    mpath.write_text(json.dumps(man, indent=1))

    sys.path.insert(0, str(REPO / "experiments/11_thermal_corruption_bench/src"))
    import tbench.hier_bootstrap as hb

    orig = hb.PB.ap_from_cache

    def patched(cache, mult, *a, **kw):
        return orig(cache, np.asarray(mult).astype(np.int64), *a, **kw)

    hb.PB.ap_from_cache = patched
    sys.argv = ["hier_bootstrap.py", "--manifest", str(mpath), "--out", args.out,
                "--n-boot", str(args.n_boot), "--seed", "0"]
    hb.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
