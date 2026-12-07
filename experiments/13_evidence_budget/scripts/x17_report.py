#!/usr/bin/env python3
"""X17 report: classify H2 (specific/adaptive/no-whitening/inconclusive)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import verdict  # noqa: E402


def classify(pi_CS: float, pi_RS: float, pi_PF: float, cs_recall_gap: float) -> str:
    if pi_CS >= 0.6 and pi_RS <= 0.4 and pi_PF <= 0.4:
        return "specific"
    if pi_CS >= 0.6 and pi_RS >= 0.6 and pi_PF >= 0.6:
        return "adaptive"
    if pi_CS < 0.4 and cs_recall_gap >= 0.05:
        return "no-whitening"
    return "inconclusive"


def _synthetic() -> dict:
    rng = np.random.default_rng(0)
    pi_CS = rng.uniform(0.5, 0.9)
    return {"pi_CS": pi_CS, "pi_RS": rng.uniform(0.1, 0.5),
            "pi_PF": rng.uniform(0.1, 0.5), "cs_recall_gap": 0.06}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="CS,W,0")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = _synthetic() if args.synthetic else {}
    decision = classify(rec.get("pi_CS", 0.5), rec.get("pi_RS", 0.5),
                        rec.get("pi_PF", 0.5), rec.get("cs_recall_gap", 0.0))
    rec["decision"] = decision
    verdict.write_verdict("H2", decision, rec, {}, ["FT-CS", "FT-W", "FT-0"],
                          3, out.parent, report_md_path=str(EXP / "reports" / "H2.md"))
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"H2": decision}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
