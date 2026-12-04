#!/usr/bin/env python3
"""G0 benchmark-sanity gate from an E00 `full`-protocol val JSON.

Rules (pre-registered): L3 mean AP drop 8-25 pp; at least 6 families lose
> 5 pp at L5; families losing < 3 pp at L3 are flagged "not a problem".
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--observed", required=True)
    ap.add_argument("--drop-min", type=float, default=8.0)
    ap.add_argument("--drop-max", type=float, default=25.0)
    ap.add_argument("--l5-count-min", type=int, default=6)
    ap.add_argument("--l5-drop", type=float, default=5.0)
    ap.add_argument("--not-a-problem", type=float, default=3.0)
    args = ap.parse_args()

    d = json.loads(Path(args.observed).read_text())
    clean = float(d["clean"]["AP"])
    pc = d["per_condition"]
    fam_l3 = {f: float(pc[f]["3"]["AP"]) for f in tc.FAMILIES}
    fam_l5 = {f: float(pc[f]["5"]["AP"]) for f in tc.FAMILIES}
    l3_drop = 100.0 * (clean - sum(fam_l3.values()) / len(fam_l3))
    l5_drops = {f: 100.0 * (clean - fam_l5[f]) for f in tc.FAMILIES}
    l5_big = [f for f, v in l5_drops.items() if v > args.l5_drop]
    flagged = [f for f, v in fam_l3.items()
               if 100.0 * (clean - v) < args.not_a_problem]
    ok = (args.drop_min <= l3_drop <= args.drop_max
          and len(l5_big) >= args.l5_count_min)
    decision = "PASS" if ok else "FAIL"
    observed = {
        "clean_AP": clean, "L3_mean_drop_pp": l3_drop,
        "L3_rule_pp": [args.drop_min, args.drop_max],
        "L5_families_over_5pp": len(l5_big), "L5_rule_count": args.l5_count_min,
        "L5_big_families": ",".join(l5_big),
        "not_a_problem_families": ",".join(flagged),
        "L3_drop_by_family_pp": json.dumps({f: round(100 * (clean - v), 2)
                                            for f, v in fam_l3.items()}),
        "L5_drop_by_family_pp": json.dumps({f: round(v, 2)
                                            for f, v in l5_drops.items()}),
    }
    gate = {
        "gate": "G0_benchmark_sanity", "node": "n1",
        "date": time.strftime("%Y-%m-%d"),
        "git_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
        "params_sha": tc.PARAMS_SHA, "split_sha": tc.SPLIT_SHA,
        "models": {"e00_ir": {"weights_sha256": None, "seeds": [0]}},
        "thresholds": {"L3_mean_drop_pp": [args.drop_min, args.drop_max],
                       "L5_families_over_5pp": args.l5_count_min},
        "observed": observed, "decision": decision,
        "provisional": True, "n_seeds": 1,
        "notes": "single-seed E00; provisional until E00-fixed seeds 0-2 exist",
    }
    gp = EXP / "results" / "gates" / "G0_benchmark_sanity.json"
    gp.parent.mkdir(parents=True, exist_ok=True)
    gp.write_text(json.dumps(gate, indent=1))
    rows = "\n".join(f"| `{k}` | {v} |" for k, v in observed.items())
    (EXP / "reports" / "G0_benchmark_sanity.md").write_text(f"""# Gate G0_benchmark_sanity

- **Decision:** {decision} (PROVISIONAL, single seed)
- **Date:** {gate['date']} · git `{gate['git_sha'][:12]}`
- **Params:** `{tc.PARAMS_SHA[:16]}` · **Split:** `{tc.SPLIT_SHA[:16]}`
- **Artifact:** `{Path(args.observed).resolve()}`

## Pre-registered rule

L3 mean AP drop **8–25 pp**; at least **6** families lose **> 5 pp at L5**;
families losing **< 3 pp at L3** are flagged "not a problem" and are kept.

## Observed

| key | value |
|---|---|
{rows}

## Caveats

This is the G0 sanity check on E00, not a claim about any student. If the rule
fails, parameters are **not** changed; the result is reported to the user.
""")
    print(json.dumps(observed, indent=1))
    raise SystemExit(0 if decision == "PASS" else 4)


if __name__ == "__main__":
    main()
