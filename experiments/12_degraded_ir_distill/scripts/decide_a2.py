#!/usr/bin/env python3
"""Choose the better of A2b / A2c after their seed-0 evaluations (P2).

Writes ``results/gates/A2_choice.json``; the queue then trains seeds 1-2 of the
chosen arm only.  The rule is fixed here, before the numbers exist: compare the
held-out mPC (primary, S2 excluded) and break ties with mPC_L45; never use the
locked test and never use an arm's clean AP to pick the winner.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "results/gates/A2_choice.json"))
    args = ap.parse_args()
    results = {}
    for arm in ("A2b", "A2c"):
        p = EXP / f"results/eval/{arm}_yolo12s_s0_e100_val_full.json"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        d = load(p)
        results[arm] = {
            "mPC": d.get("mPC"),
            "mPC_heldout_primary_excl_S2": d.get("mPC_heldout_primary_excl_S2"),
            "mPC_L45": d.get("mPC_L45"),
            "clean_AP": (d.get("clean") or {}).get("AP"),
            "file": str(p),
        }
    key = "mPC_heldout_primary_excl_S2"
    ranked = sorted(results, key=lambda a: (
        results[a][key] if results[a][key] is not None else -1,
        results[a]["mPC_L45"] if results[a]["mPC_L45"] is not None else -1),
        reverse=True)
    out = {"arm": ranked[0], "ranked": ranked, "rule": "max held-out mPC "
           "(S2 excluded), tie-break mPC_L45", "results": results}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[decide_a2] chose {out['arm']} ({key}={results[out['arm']][key]})")


if __name__ == "__main__":
    main()
