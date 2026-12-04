#!/usr/bin/env python3
"""P3 harness-reproduction gate.

Checks E00 clean AP on val and test through the ThermalChain harness, plus the
square-letterbox paired-path figure (recorded, not gated on a hard tolerance).
Writes results/gates/P3_harness_repro.json and reports/P3_harness_repro.md.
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


def _ap(path: Path) -> float:
    d = json.loads(path.read_text())
    return float(d.get("clean", d).get("AP", d.get("AP")))


def _paired_ap(path: Path) -> float:
    d = json.loads(path.read_text())
    return float(d["models"]["e00"]["cells"]["clean__clean"]["AP"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--paired", default=None)
    ap.add_argument("--expected-val", type=float, default=0.58757)
    ap.add_argument("--tol-val", type=float, default=0.0005)
    ap.add_argument("--expected-test", type=float, default=0.57828)
    ap.add_argument("--tol-test", type=float, default=0.0002)
    ap.add_argument("--paired-expected", type=float, default=0.5883)
    args = ap.parse_args()

    val = _ap(Path(args.val))
    test = _ap(Path(args.test))
    paired = _paired_ap(Path(args.paired)) if args.paired else None
    ok_val = abs(val - args.expected_val) <= args.tol_val
    ok_test = abs(test - args.expected_test) <= args.tol_test
    decision = "PASS" if (ok_val and ok_test) else "FAIL"

    observed = {
        "val_AP": val, "val_expected": args.expected_val,
        "val_abs_diff": abs(val - args.expected_val), "val_ok": ok_val,
        "test_AP": test, "test_expected": args.expected_test,
        "test_abs_diff": abs(test - args.expected_test), "test_ok": ok_test,
        "paired_val_AP": paired,
        "paired_expected": args.paired_expected if paired is not None else None,
        "paired_abs_diff": (abs(paired - args.paired_expected)
                            if paired is not None else None),
    }
    gate = {
        "gate": "P3_harness_repro", "node": "n1",
        "date": time.strftime("%Y-%m-%d"),
        "git_sha": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
        "params_sha": tc.PARAMS_SHA, "split_sha": tc.SPLIT_SHA,
        "models": {"e00_ir": {"weights_sha256": "see LOCK_e00_ir.json",
                              "seeds": [0]}},
        "thresholds": {"val": [args.expected_val, args.tol_val],
                       "test": [args.expected_test, args.tol_test]},
        "observed": observed,
        "decision": decision, "provisional": False, "n_seeds": 1,
        "notes": "E00 clean reproduction through eval_corrupt.py",
    }
    gp = EXP / "results" / "gates" / "P3_harness_repro.json"
    gp.parent.mkdir(parents=True, exist_ok=True)
    gp.write_text(json.dumps(gate, indent=1))
    rows = "\n".join(f"| `{k}` | {v} |" for k, v in observed.items())
    (EXP / "reports" / "P3_harness_repro.md").write_text(f"""# Gate P3_harness_repro

- **Decision:** {decision}
- **Date:** {gate['date']} · git `{gate['git_sha'][:12]}`
- **Params:** `{tc.PARAMS_SHA[:16]}` · **Split:** `{tc.SPLIT_SHA[:16]}`

## Pre-registered rule

Clean E00 must give **val 0.58757 ± 0.0005** and **test 0.57828 ± 0.0002**
through `eval_corrupt.py`. The paired square-letterbox path is recorded against
the internal-audit figure 0.5883 (no hard gate).

## Observed

| key | value |
|---|---|
{rows}

## Caveats

The test score is only valid under `results/LOCK_e00_ir.json`; the gate fails
closed if the harness, GT or split changed.
""")
    print(json.dumps(observed, indent=1))
    raise SystemExit(0 if decision == "PASS" else 4)


if __name__ == "__main__":
    main()
