#!/usr/bin/env python3
"""survivor_b_stats.py — excess/recovery tables + verdict_B (Survivor B)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
S_SET = ("D2_stripes", "D4_defects", "T1_jpeg", "P2_hotsource")
U_SET = ("D1_netd", "D3_pixelfpn", "S1_lowcontrast")


def _cell(res: dict, op: str, sev: int):
    return res.get(f"fam:{op}:sev:{sev}")


def verdict_b(recovery_s5: float, swap_u5: float, pen_struct: float,
              pen_white: float, pen_smooth: float, rec_s1: float | None) -> dict:
    t1 = recovery_s5 >= 0.50 and swap_u5 <= 0.5
    if t1 and rec_s1 is not None and rec_s1 < 0.25:
        t1_label = "PASS-1SEED"
    elif t1:
        t1_label = "PASS"
    else:
        t1_label = "FAIL"
    t2 = pen_struct >= 3.0 * max(pen_white, 0.3) and pen_smooth <= pen_white + 0.5
    if recovery_s5 < 0.20:
        verdict = "DEAD"
    elif t1 and t2:
        verdict = "ALIVE"
    elif t1 != t2:
        verdict = "PARTIAL"
    else:
        verdict = "DEAD" if recovery_s5 < 0.20 else "PARTIAL"
    return {"verdict": verdict, "test1": t1_label, "test2_pass": bool(t2),
            "recovery_S_sev5": recovery_s5, "swap_gain_U_sev5_pp": swap_u5,
            "penalty_struct_word": pen_struct, "penalty_white_pp": pen_white,
            "penalty_smooth_pp": pen_smooth, "recovery_seed1_S": rec_s1}


def _load(bdir: Path, model: str, mode: str):
    p = bdir / f"{model}_{mode}.json"
    return json.loads(p.read_text())["results"] if p.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--b-dir", default=str(EXP / "results/survivor/B"))
    args = ap.parse_args()
    bdir = Path(args.b_dir)
    e30p = _load(bdir, "e30", "plain"); e30s = _load(bdir, "e30", "swap")
    e30r = _load(bdir, "e30", "rev")
    e14p = _load(bdir, "e14", "plain"); e10p = _load(bdir, "e10", "plain")
    rows = []
    rec_s, swap_u = [], []
    for op in sorted(set(list(e30p) + list(e14p))):
        if op == "clean":
            continue
        try:
            fam, sev = op.split(":")[1], int(op.split(":")[3])
        except Exception:
            continue
        gap14 = (e14p.get(op, np.nan) - e30p.get(op, np.nan)) * 100 if op in e14p and op in e30p else float("nan")
        swap_gain = (e30s.get(op, np.nan) - e30p.get(op, np.nan)) * 100 if op in e30s and op in e30p else float("nan")
        rec = swap_gain / gap14 if gap14 == gap14 and gap14 >= 1.0 else float("nan")
        rows.append({"op": fam, "sev": sev, "gap14_pp": gap14, "swap_gain_pp": swap_gain,
                     "recovery14": rec})
        if sev == 5 and fam in S_SET and rec == rec:
            rec_s.append(rec)
        if sev == 5 and fam in U_SET and swap_gain == swap_gain:
            swap_u.append(abs(swap_gain))
    eq = {}
    eqp = _load(bdir, "e30", "eqpower"); eq14 = _load(bdir, "e14", "eqpower")
    pens = {}
    for art in ("white", "colstripe", "rowstripe", "block8", "deadline", "smooth"):
        k = f"{art}@16"
        if k in eqp and k in eq14:
            pens[art] = ((eqp["clean"] - eqp[k]) - (eq14["clean"] - eq14[k])) * 100
    struct = float(np.mean([pens[a] for a in ("colstripe", "rowstripe", "block8", "deadline") if a in pens])) if pens else float("nan")
    v = verdict_b(float(np.mean(rec_s)) if rec_s else float("nan"),
                  float(np.mean(swap_u)) if swap_u else float("nan"),
                  struct, pens.get("white", float("nan")),
                  pens.get("smooth", float("nan")), None)
    v["provisional"] = not rec_s
    bdir.mkdir(parents=True, exist_ok=True)
    with open(bdir / "excess_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["op"])
        w.writeheader(); w.writerows(rows)
    (bdir / "verdict_B.json").write_text(json.dumps(v, indent=1) + "\n")
    print(json.dumps(v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
