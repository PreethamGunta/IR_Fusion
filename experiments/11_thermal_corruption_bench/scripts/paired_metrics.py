#!/usr/bin/env python3
"""Summarise eval_paired_corrupt outputs (fused 6-channel models)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402


def _parse(cond: str):
    if cond.startswith("fam:"):
        p = cond.split(":")
        return p[1], int(p[3])
    return None


def summarise(report: dict, name: str) -> dict:
    cells = report["models"][name]["cells"]
    clean = cells.get("clean__clean", {}).get("AP")
    per = {}
    for key, rec in cells.items():
        if not key.endswith("__clean"):
            continue
        ir = key[:-len("__clean")]
        fs = _parse(ir)
        if fs is None:
            continue
        fam, sev = fs
        per.setdefault(fam, {})[str(sev)] = float(rec["AP"])
    vals = [per[f][str(s)] for f in tc.FAMILIES for s in tc.SEVERITIES
            if f in per and str(s) in per[f]]
    def mean(fams, sevs=tc.SEVERITIES):
        v = [per[f][str(s)] for f in fams for s in sevs
             if f in per and str(s) in per[f]]
        return sum(v) / len(v) if v else None
    fam_means = {f: mean([f]) for f in per}
    worst = min(fam_means, key=fam_means.get) if fam_means else None
    return {
        "channels": report["models"][name].get("channels"),
        "clean_AP": clean,
        "mPC": sum(vals) / len(vals) if vals else None,
        "mPC_L13": mean(tc.FAMILIES, (1, 2, 3)),
        "mPC_L45": mean(tc.FAMILIES, (4, 5)),
        "rPC": (sum(vals) / len(vals) / clean) if vals and clean else None,
        "mPC_seen": mean(tc.SEEN),
        "mPC_heldout": mean(tc.HELDOUT),
        "mPC_heldout_L45": mean(tc.HELDOUT, (4, 5)),
        "mPC_heldout_primary_excl_S2": mean([f for f in tc.HELDOUT
                                             if f not in tc.BOX_AWARE]),
        "S2_stress_row": per.get("S2_crossover"),
        "worst_family": {"name": worst, "AP": fam_means[worst]} if worst else None,
        "family_mean_AP": fam_means,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=str(EXP / "reports" / "P4_paired_summary.md"))
    args = ap.parse_args()
    out = {"sources": args.input, "models": {}}
    for path in args.input:
        d = json.loads(Path(path).read_text())
        for name in d["models"]:
            out["models"][name] = summarise(d, name)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    rows = ["| model | clean | mPC | L13 | L45 | seen | held | held-L45 | worst |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for n, r in out["models"].items():
        w = r["worst_family"]
        rows.append(f"| {n} | {r['clean_AP']} | {r['mPC']} | {r['mPC_L13']} | "
                    f"{r['mPC_L45']} | {r['mPC_seen']} | {r['mPC_heldout']} | "
                    f"{r['mPC_heldout_L45']} | {w['name'] if w else ''} "
                    f"({w['AP'] if w else ''}) |")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(
        "# Paired fused-model summary\n\n"
        "Square 640×640 paired harness, IR corrupted pre-letterbox, RGB clean.\n\n"
        + "\n".join(rows) + "\n\n"
        "AP values come from the paired harness and are not the rect `eval_corrupt` "
        "axis; do not mix them in one table.\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
