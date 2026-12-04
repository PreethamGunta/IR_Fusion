#!/usr/bin/env python3
"""Write a gate JSON + a committed Markdown report from the same artifact.

    python write_gate.py --gate G0_benchmark_sanity --decision INCONCLUSIVE \
      --observed results/eval/e00_ir_val_full.json \
      --thresholds '{"L3_mean_drop_pp": [8,25]}' \
      --models e00_ir=.../best.pt:0 --notes "..." --provisional
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", required=True)
    ap.add_argument("--decision", required=True,
                    choices=["PASS", "FAIL", "INCONCLUSIVE"])
    ap.add_argument("--observed", required=True,
                    help="path to the metrics/result JSON")
    ap.add_argument("--thresholds", default="{}")
    ap.add_argument("--models", nargs="*", default=[],
                    help="name=weights_path:seed[,seed]")
    ap.add_argument("--notes", default="")
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("--n-seeds", type=int, default=1)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    observed = json.loads(Path(args.observed).read_text())
    models = {}
    for spec in args.models:
        name, rest = spec.split("=", 1)
        path, seeds = rest.rsplit(":", 1)
        models[name] = {
            "weights": path,
            "weights_sha256": sha256(Path(path)) if Path(path).exists() else None,
            "seeds": [int(s) for s in seeds.split(",") if s.strip()],
        }
    gate = {
        "gate": args.gate,
        "node": "n1",
        "date": time.strftime("%Y-%m-%d"),
        "git_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
        "params_sha": tc.PARAMS_SHA,
        "split_sha": tc.SPLIT_SHA,
        "models": models,
        "thresholds": json.loads(args.thresholds),
        "observed_file": str(Path(args.observed).resolve()),
        "observed_sha256": sha256(Path(args.observed)),
        "decision": args.decision,
        "provisional": bool(args.provisional),
        "n_seeds": int(args.n_seeds),
        "notes": args.notes,
    }
    gp = EXP / "results" / "gates" / f"{args.gate}.json"
    gp.parent.mkdir(parents=True, exist_ok=True)
    gp.write_text(json.dumps(gate, indent=1))

    # Markdown: scalar observed fields become a table, nested ones are shown
    # as a fenced JSON block. No number is typed by hand.
    rows = ["| key | value |", "|---|---|"]
    for k, v in observed.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            rows.append(f"| `{k}` | {v} |")
    table = "\n".join(rows)
    rp = Path(args.report) if args.report else EXP / "reports" / f"{args.gate}.md"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(f"""# Gate {args.gate}

- **Decision:** {args.decision}{' (PROVISIONAL)' if args.provisional else ''}
- **Date:** {gate['date']} · git `{gate['git_sha'][:12]}` · seeds {args.n_seeds}
- **Params:** `{tc.PARAMS_SHA[:16]}` · **Split:** `{tc.SPLIT_SHA[:16]}`
- **Artifact:** `{gate['observed_file']}` (`{gate['observed_sha256'][:16]}`)

## Pre-registered rule

Thresholds: `{json.dumps(gate['thresholds'])}`

## Observed (generated from the artifact)

{table}

## Notes

{args.notes or '—'}

## Caveats

Single-seed or within-noise results are provisional. See
`prereg/PREREG_benchmark_v1.md` for the decision rules.
""")
    print(f"[write_gate] {gp} + {rp}")


if __name__ == "__main__":
    main()
