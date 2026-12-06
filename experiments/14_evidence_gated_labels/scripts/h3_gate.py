"""Evaluate H3: mPC contrasts from per-arm prediction tables.

Inputs are per-cell AP tables written by the eval step, one file per (arm, seed)
with JSON ``{"cells": {"FAMILY@SEV": ap, ...}}`` and a clean table
``{"cells": {"FAMILY@SEV": ap}}``.  The script computes mPC per arm/seed on the
21 held-out cells, the pre-registered contrasts (gated vs plain/soft/random),
and the H3 / H3-share verdicts from ``H3_PREREG.md``.

``--synthetic N`` runs the whole path on fabricated cells and never reads data.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from egate.h3metric import h3_contrasts, h3_cells, mPC  # noqa: E402

HELDOUT_FAMILIES = ("A1_fog", "G1_altitude", "O2_inertia", "D3_pixelfpn",
                    "D4_defects", "P2_hotsource", "T2_h264")


def _cells_from_json(path: Path, families) -> dict[tuple[str, int], float]:
    raw = json.loads(path.read_text())["cells"]
    out = {}
    for (fam, sev) in h3_cells(list(families)):
        out[(fam, sev)] = float(raw[f"{fam}@{sev}"])
    return out


def compute_verdict(mpc_by_arm_seed: dict[str, list[float]],
                    share_by_seed: list[float]) -> dict:
    contrasts = h3_contrasts(mpc_by_arm_seed)
    gp = contrasts["gated-plain"]["mean_pp"]
    gr = contrasts["gated-random"]["mean_pp"]
    all_pos = all(c["mean_pp"] > 0 and c["p_holm"] < 0.05 for c in contrasts.values())
    if gp < 0.2 or abs(gr) < 0.2:
        decision = "FAIL"
        reason = ("gated-plain < +0.2 pp" if gp < 0.2
                  else "gated within 0.2 pp of random")
    elif gp >= 0.5 and all_pos:
        decision = "PASS"
        reason = "gated-plain >= +0.5 pp and all contrasts > 0 with Holm p < 0.05"
    else:
        decision = "FAIL"
        reason = "did not reach the pre-registered PASS threshold"
    share = float(np.mean(share_by_seed)) if share_by_seed else float("nan")
    share_ok = 0.03 <= share <= 0.40
    return {"H3": {"decision": decision, "reason": reason, "contrasts": contrasts,
                   "gated_plain_pp": gp},
            "H3_share": {"mean": share, "pass": share_ok}}


def _synthetic() -> tuple[dict[str, list[float]], list[float]]:
    rng = np.random.default_rng(0)
    base = {"plain": 0.60, "soft": 0.605, "random": 0.601, "gated": 0.609}
    mpc = {a: list(base[a] + rng.normal(0, 0.002, size=5)) for a in base}
    share = list(0.10 + rng.normal(0, 0.01, size=5))
    return mpc, share


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ap-dir", default=None, help="dir with {arm}_s{seed}.json")
    ap.add_argument("--clean", default=None, help="clean cells JSON")
    ap.add_argument("--share", default=None, help="JSON list of per-seed ignored share")
    ap.add_argument("--families", default=",".join(HELDOUT_FAMILIES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args()

    if args.synthetic:
        mpc_by_arm, share = _synthetic()
        families = args.families.split(",")
    else:
        if not (args.ap_dir and args.clean and args.share):
            print("need --ap-dir --clean --share (or --synthetic N)")
            return 2
        families = args.families.split(",")
        cells = h3_cells(families)
        clean = _cells_from_json(Path(args.clean), families)
        mpc_by_arm: dict[str, list[float]] = {}
        for path in sorted(glob.glob(f"{args.ap_dir}/*_s*.json")):
            stem = Path(path).stem
            arm, seed = stem.rsplit("_s", 1)
            arm_ap = _cells_from_json(Path(path), families)
            mpc_by_arm.setdefault(arm, []).append(mPC(arm_ap, clean, cells))
        share = json.loads(Path(args.share).read_text())

    verdict = compute_verdict(mpc_by_arm, share)
    verdict["mpc_by_arm_seed"] = mpc_by_arm
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=1, sort_keys=True) + "\n")
    print(json.dumps(verdict["H3"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
