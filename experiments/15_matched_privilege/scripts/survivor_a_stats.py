#!/usr/bin/env python3
"""survivor_a_stats.py — tax table + verdict_A (Survivor A)."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(REPO / "experiments/09_graph_fusion/src"))

M_SET = ("S1_lowcontrast", "O1_defocus", "D1_netd", "A1_fog", "G1_altitude", "O2_inertia")
PH_SET = ("O3_biasfield", "P1_agc")
OPS15 = ("S1_lowcontrast", "S2_crossover", "A1_fog", "G1_altitude", "O1_defocus",
         "O2_inertia", "O3_biasfield", "D1_netd", "D2_stripes", "D3_pixelfpn",
         "D4_defects", "P1_agc", "P2_hotsource", "T1_jpeg", "T2_h264")


def decide_a(dt_s5_by_seed: dict, dt_by_seed_op: dict) -> dict:
    """Pure verdict logic (§6.1). dt_s5_by_seed: seed->ΔT_s5(pp); dt_by_seed_op: seed->op->ΔT@5."""
    vals = list(dt_s5_by_seed.values())
    mean_dt = float(np.mean(vals)) if vals else float("nan")
    def _mean_op(ops):
        per = []
        for seed, m in dt_by_seed_op.items():
            xs = [m[o] for o in ops if o in m]
            if xs:
                per.append(float(np.mean(xs)))
        return float(np.mean(per)) if per else float("nan")
    m_mean, ph_mean = _mean_op(M_SET), _mean_op(PH_SET)
    sign_inconsistent = any(v > 0 for v in vals) and any(v < 0 for v in vals)
    if mean_dt >= 1.5 and vals and all(v > 0 for v in vals) and m_mean > ph_mean:
        verdict = "ALIVE"
    elif mean_dt < 0.5 or sign_inconsistent:
        verdict = "DEAD"
    else:
        verdict = "WEAK"
    return {"verdict": verdict, "dT_s5_mean_pp": mean_dt,
            "dT_s5_by_seed": {str(k): v for k, v in dt_s5_by_seed.items()},
            "M_mean_pp": m_mean, "Ph_mean_pp": ph_mean}


def _ap_of(entry):
    if isinstance(entry, dict):
        return float(entry.get("AP", 0.0)) * 100.0
    return float(entry) * 100.0


def _parse_cond(key: str):
    m = re.search(r"sev[:_]?(\d)", key)
    sev = int(m.group(1)) if m else 0
    for op in OPS15:
        if op in key:
            return op, sev
    return key, sev


def load_eval(path: Path):
    d = json.loads(path.read_text())
    ap = {("clean", 0): _ap_of(d["clean"])}
    for k, v in (d.get("per_condition") or {}).items():
        if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
            for sev_s, entry in v.items():  # nested {op: {sev: {AP}}}
                ap[(k, int(sev_s))] = _ap_of(entry)
        else:
            ap[_parse_cond(k)] = _ap_of(v)
    return ap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", default=str(EXP / "results/survivor/A"))
    ap.add_argument("--gt", default=str(REPO / "experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a_dir = Path(args.a_dir)
    rows = []
    tax: dict[int, dict] = {}
    dt_s5: dict[int, float] = {}
    dt_op: dict[int, dict] = {}
    from privkd.survivor import pred_stats
    from eval.coco_eval import evaluate as coco_evaluate
    gt = json.loads(Path(args.gt).read_text())
    gbi = pred_stats.gt_by_image(gt)
    dense, sparse = pred_stats.dense_sparse(gt)
    for seed in (0, 1, 2):
        model = f"yolo26s_ir_s{seed}"
        pn = a_dir / f"{model}_nms_val_sev135.json"
        po = a_dir / f"{model}_o2o_val_sev135.json"
        if not (pn.exists() and po.exists()):
            continue
        an, ao = load_eval(pn), load_eval(po)
        tax[seed] = {}
        dt_op[seed] = {}
        dt_vals = []
        for (op, sev), apn in sorted(an.items()):
            if (op, sev) not in ao:
                continue
            t = apn - ao[(op, sev)]
            tax[seed][(op, sev)] = t
            if sev == 5:
                dt_vals.append(t - (an[("clean", 0)] - ao[("clean", 0)]))
                dt_op[seed][op] = t - (an[("clean", 0)] - ao[("clean", 0)])
            rows.append({"seed": seed, "model": model, "op": op, "sev": sev,
                         "ap_nms": apn, "ap_o2o": ao[(op, sev)], "tax": t})
        if dt_vals:
            dt_s5[seed] = float(np.mean(dt_vals))
    verdict = decide_a(dt_s5, dt_op)
    verdict["provisional"] = len(dt_s5) < 3
    a_dir.mkdir(parents=True, exist_ok=True)
    with open(a_dir / "tax_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "model", "op", "sev", "ap_nms", "ap_o2o", "tax"])
        w.writeheader(); w.writerows(rows)
    (a_dir / "verdict_A.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(json.dumps(verdict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
