#!/usr/bin/env python3
"""Assemble a gate's machine-readable JSON and committed Markdown report.

This is deliberately a *table assembler*, not a statistics engine: node 1's
``hier_bootstrap.py`` owns the confidence intervals.  Pass the per-seed eval
JSONs produced by ``eval_corrupt.py`` and the pre-registered contrast names;
the script records the resolved numbers, the weights/params/prereg SHAs and the
decision you give it, in the exact gate schema.

    python scripts/assemble_gate.py --gate B1 \
      --arm a:0=results/eval/a_yolo12s_s0_e60_val_sev135.json \
      --arm b:0=results/eval/b_yolo12s_s0_e60_val_sev135.json \
      --contrast b-a --decision INCONCLUSIVE \
      --rule "b-a >= +1.0 pp mPC_heldout with clean AP no worse than 0.3 pp" \
      --notes "screens, seed 0"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse",
                                        "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_eval(path: Path) -> dict:
    d = json.loads(Path(path).read_text())
    return {
        "file": str(path),
        "weights_sha256": d.get("weights_sha256"),
        "val": {
            "clean_AP": (d.get("clean") or {}).get("AP"),
            "mPC": d.get("mPC"),
            "mPC_heldout": d.get("mPC_heldout"),
            "mPC_heldout_primary_excl_S2": d.get("mPC_heldout_primary_excl_S2"),
            "mPC_L45": d.get("mPC_L45"),
            "mPC_heldout_L45": d.get("mPC_heldout_L45"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--arm", action="append", default=[],
                    help="arm:seed=eval.json (repeatable)")
    ap.add_argument("--contrast", action="append", default=[],
                    help="a-b (repeatable)")
    ap.add_argument("--decision", default="INCONCLUSIVE",
                    choices=["PASS", "FAIL", "INCONCLUSIVE"])
    ap.add_argument("--rule", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("--thresholds", default="{}",
                    help="JSON object of the applied thresholds")
    ap.add_argument("--kd", action="append", default=[],
                    help="arm=median,p90 (repeatable)")
    ap.add_argument("--prereg", default=str(EXP / "prereg" / "PREREG_method_v1.md"))
    ap.add_argument("--params-sha", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    arms: dict[str, dict] = defaultdict(lambda: {"seeds": [], "runs": [],
                                                 "weights_sha256": [],
                                                 "val": {}})
    for spec in args.arm:
        key, path = spec.split("=", 1)
        arm, _, seed = key.partition(":")
        e = load_eval(Path(path))
        arms[arm]["seeds"].append(int(seed) if seed else 0)
        arms[arm]["runs"].append(e["file"])
        arms[arm]["weights_sha256"].append(e["weights_sha256"])
        # one eval per seed; keep the first seed's decomposition under "val"
        if not arms[arm]["val"]:
            arms[arm]["val"] = e["val"]

    contrasts = {}
    for spec in args.contrast:
        a, b = spec.split("-", 1)
        if a not in arms or b not in arms:
            continue
        seeds = sorted(set(arms[a]["seeds"]) & set(arms[b]["seeds"]))
        diffs = []
        for s in seeds:
            va = _eval_for_seed(args.arm, a, s)
            vb = _eval_for_seed(args.arm, b, s)
            if va is None or vb is None:
                continue
            diffs.append(va - vb)
        contrasts[spec] = {
            "mean": sum(diffs) / len(diffs) if diffs else None,
            "ci95": None,  # node 1's hier_bootstrap.py fills this
            "n_seeds": len(diffs),
            "paired_diffs": diffs,
            "mde_note": "2.8*sd_diff/sqrt(5); see hier_bootstrap",
        }

    kd = {}
    for spec in args.kd:
        arm, values = spec.split("=", 1)
        med, _, p90 = values.partition(",")
        kd[arm] = {"median": float(med), "p90": float(p90 or "nan")}

    params_sha = args.params_sha
    if params_sha is None:
        try:
            import sys
            sys.path.insert(0, str(EXP / "src"))
            from dirkd import tcorrupt_shim as tc
            params_sha = tc.PARAMS_SHA
        except Exception:
            params_sha = "unknown"

    gate = {
        "gate": args.gate, "node": "n2",
        "date": time.strftime("%Y-%m-%d"),
        "git_sha": git_sha(), "params_sha": params_sha,
        "prereg_sha": sha256(Path(args.prereg)) if Path(args.prereg).exists() else None,
        "arms": dict(arms), "contrasts": contrasts,
        "thresholds": json.loads(args.thresholds),
        "decision": args.decision, "provisional": bool(args.provisional),
        "kd_over_det": kd, "notes": args.notes,
    }
    out_json = Path(args.out_json or EXP / "results" / "gates" / f"{args.gate}.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(gate, indent=1) + "\n")

    lines = [f"# {args.gate}", "",
             f"*Date:* {gate['date']} · *decision:* **{gate['decision']}**"
             f"{' (PROVISIONAL)' if gate['provisional'] else ''}", "",
             "## Question / pre-registered rule", "", args.rule or "(not given)", "",
             "## Arms", "",
             "| arm | seeds | clean AP | mPC | mPC_heldout | mPC_heldout (no S2) | mPC_L45 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for arm, rec in arms.items():
        v = rec["val"]
        lines.append(f"| {arm} | {rec['seeds']} | {_f(v.get('clean_AP'))} | "
                     f"{_f(v.get('mPC'))} | {_f(v.get('mPC_heldout'))} | "
                     f"{_f(v.get('mPC_heldout_primary_excl_S2'))} | "
                     f"{_f(v.get('mPC_L45'))} |")
    lines += ["", "## Contrasts", "",
              "| contrast | mean | n seeds | ci95 |", "|---|---:|---:|---|"]
    for name, rec in contrasts.items():
        lines.append(f"| {name} | {_f(rec['mean'])} | {rec['n_seeds']} | "
                     "pending node-1 hier_bootstrap |")
    lines += ["", "## Decision", "", args.decision, "", "## Caveats", "",
              args.notes or "(none)", "",
              "Numbers are from `results/eval/*.json`; confidence intervals and "
              "Holm correction are node 1's `hier_bootstrap.py`.", ""]
    out_md = Path(args.out_md or EXP / "reports" / f"{args.gate}.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines))
    print(f"[gate] wrote {out_json} and {out_md}")


def _eval_for_seed(specs: list[str], arm: str, seed: int) -> float | None:
    for spec in specs:
        key, path = spec.split("=", 1)
        a, _, s = key.partition(":")
        if a != arm or (s and int(s) != seed):
            continue
        d = json.loads(Path(path).read_text())
        return d.get("mPC_heldout_primary_excl_S2", d.get("mPC"))
    return None


def _f(v) -> str:
    return "—" if v is None else f"{float(v):.4f}"


if __name__ == "__main__":
    main()
