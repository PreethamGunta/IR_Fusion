#!/usr/bin/env python3
"""H3 gate: mPC contrasts from the 20 held-out eval JSONs, verdict per the ledger."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(REPO / "experiments" / "13_evidence_budget" / "src"))

from ebudget import ledger, verdict  # noqa: E402
from ebudget.paths import EXP11, gt_path  # noqa: E402

POLICIES = ("plain", "soft", "random", "gated")
HELDOUT = ("A1_fog", "G1_altitude", "O2_inertia", "D3_pixelfpn",
           "D4_defects", "P2_hotsource", "T2_h264")
SEVERITIES = (1, 3, 5)


def cells() -> list[str]:
    return [f"fam:{f}:sev:{s}" for f in HELDOUT for s in SEVERITIES]


def _decision(contrasts: dict) -> tuple[str, str, float]:
    gp = contrasts["gated-plain"]["mean"]
    gr = contrasts["gated-random"]["mean"]
    names = ("gated-plain", "gated-soft", "gated-random")
    all_pos = all(contrasts[n]["mean"] > 0 and contrasts[n]["p_holm"] < 0.05
                  for n in names)
    if gp < 0.002 or abs(gr) < 0.002:
        decision = "KILL"
        reason = ("gated-plain < +0.2 pp" if gp < 0.002
                  else "gated within 0.2 pp of random")
    elif gp >= 0.005 and all_pos:
        decision = "PASS"
        reason = "gated-plain >= +0.5 pp and all contrasts > 0 with Holm p < 0.05"
    else:
        decision = "INCONCLUSIVE"
        reason = "did not reach the pre-registered PASS threshold"
    p_for_holm = max((contrasts[n]["p_two_sided"] / 2 if contrasts[n]["mean"] > 0
                      else 1.0) for n in names)
    return decision, reason, p_for_holm


def _secondary(runs_dir: Path, policies, seeds) -> dict:
    out = {}
    for p in policies:
        per = {}
        for k in seeds:
            m = runs_dir / f"h3_{p}_s{k}_e30" / "ref_meta.json"
            if m.exists():
                rm = json.loads(m.read_text())
                per[str(k)] = {"ignored_share": rm.get("gate_summary", {}).get("ignored_share"),
                               "median_d_fast": rm.get("gate_summary", {}).get("median_d_fast"),
                               "best_val": rm.get("best_val_mAP50_95")}
        out[p] = per
    return out


def _synthetic(out: Path, seeds) -> dict:
    rng = np.random.default_rng(0)
    base = {"plain": 0.600, "soft": 0.605, "random": 0.601, "gated": 0.609}
    contrasts = {}
    for n, other in (("gated-plain", "plain"), ("gated-soft", "soft"),
                     ("gated-random", "random")):
        d = (base["gated"] - base[other]) + rng.normal(0, 0.0004, size=1000)
        contrasts[n] = {"mean": float(d.mean()), "p_two_sided": 0.001,
                        "p_holm": 0.003, "ci95": [float(np.percentile(d, 2.5)),
                                                  float(np.percentile(d, 97.5))]}
    return contrasts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(EXP / "results" / "eval"))
    ap.add_argument("--preds-root", default=str(EXP / "results" / "preds"))
    ap.add_argument("--runs-dir", default=str(EXP / "runs"))
    ap.add_argument("--out", default=str(EXP / "results" / "H3"))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        contrasts = _synthetic(out, seeds)
        decision, reason, p_for_holm = _decision(contrasts)
        rec = {"id": "H3", "decision": decision, "reason": reason,
               "gated_plain_pp": contrasts["gated-plain"]["mean"] * 100,
               "p_for_holm": p_for_holm, "contrasts": contrasts,
               "synthetic": True}
        (out / "verdict.json").write_text(json.dumps(rec, indent=1) + "\n")
        (out / decision).write_text("synthetic\n")
        print(json.dumps({"H3": decision, "gated-plain(pp)":
                          contrasts["gated-plain"]["mean"] * 100}, indent=1))
        return 0

    ledger.assert_frozen()
    evald = Path(args.eval_dir)
    missing = []
    for p in POLICIES:
        for k in seeds:
            f = evald / f"h3_{p}_s{k}_e30_val_sev135.json"
            if not f.exists():
                missing.append(str(f))
    if missing:
        print("BLOCKED: missing eval JSONs:\n  " + "\n  ".join(missing))
        return 4

    gt = gt_path("val")
    conds = cells()
    arms = {}
    preds_root = Path(args.preds_root)
    for p in POLICIES:
        arms[p] = {}
        for k in seeds:
            run = f"h3_{p}_s{k}_e30"
            arms[p][str(k)] = {c: str(preds_root / run / "val" / f"{c}.json")
                               for c in conds}
    manifest = {"gt": str(gt), "conditions": conds, "arms": arms,
                "contrasts": [{"name": "gated-plain", "A": "gated", "B": "plain"},
                              {"name": "gated-soft", "A": "gated", "B": "soft"},
                              {"name": "gated-random", "A": "gated", "B": "random"}]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    hb = EXP11 / "src" / "tbench" / "hier_bootstrap.py"
    r = subprocess.run([sys.executable, str(hb), "--manifest",
                        str(out / "manifest.json"), "--out", str(out / "boot.json"),
                        "--n-boot", str(args.n_boot), "--seed", "0"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        return 4
    boot = json.loads((out / "boot.json").read_text())
    contrasts = boot["contrasts"]
    decision, reason, p_for_holm = _decision(contrasts)
    secondary = _secondary(Path(args.runs_dir), POLICIES, seeds)

    verdict.write_verdict(
        "H3", decision,
        {"contrasts": contrasts, "p_for_holm": p_for_holm, "reason": reason},
        {"pass": {"gated-plain": 0.005, "holm": 0.05}, "kill": {"gated-plain": 0.002,
                                                               "gated-random": 0.002}},
        list(POLICIES), len(seeds), out,
        report_md_path=str(EXP / "reports" / "H3.md"))
    (out / decision).write_text(time_str())
    gp_ci = contrasts["gated-plain"]["ci95"]
    if (gp_ci[1] - gp_ci[0]) / 2 > 0.005:
        (out / "EXTEND").write_text(time_str())
    print(json.dumps({"H3": decision, "gated-plain(pp)":
                      contrasts["gated-plain"]["mean"] * 100,
                      "p_for_holm": p_for_holm}, indent=1))
    return 0


def time_str() -> str:
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
