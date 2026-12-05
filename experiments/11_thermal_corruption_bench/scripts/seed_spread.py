#!/usr/bin/env python3
"""A3 seed spread from clean val evals of the E00-fixed seeds."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="name=path/to/eval_clean.json")
    ap.add_argument("--out", default=str(EXP / "results" / "seed_spread.json"))
    ap.add_argument("--report", default=str(EXP / "reports" / "P1a_seed_spread.md"))
    args = ap.parse_args()

    aps = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        d = json.loads(Path(path).read_text())
        aps[name] = float(d["clean"]["AP"])
    vals = list(aps.values())
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    sd_pp = 100.0 * sd
    scale = max(1.0, sd_pp / 0.4)
    decisive_pp = 0.8 * scale
    mde5_pp = 2.8 * sd_pp / (5 ** 0.5) if len(vals) > 1 else None
    out = {
        "seeds": aps,
        "n_seeds": len(vals),
        "mean_AP": statistics.mean(vals),
        "sd_AP": sd,
        "sd_pp": sd_pp,
        "range_pp": 100.0 * (max(vals) - min(vals)),
        "threshold_scale": scale,
        "single_seed_decisive_pp": decisive_pp,
        "MDE_5seeds_pp": mde5_pp,
        "rule": ("sd > 0.4 pp scales every pp threshold by sd/0.4; "
                 "single-seed contrast decisive only if |delta| >= 0.8*scale pp"),
        "provisional": True,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    rows = "\n".join(f"| {k} | {v:.6f} |" for k, v in aps.items())
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(f"""# P1a seed spread (E00-fixed, clean val)

**PROVISIONAL** — {len(vals)} seeds, pycocotools clean val AP.

| seed | val AP |
|---|---:|
{rows}

- mean **{out['mean_AP']:.6f}**, sd **{out['sd_AP']:.6f}** ({sd_pp:.3f} pp)
- range {out['range_pp']:.3f} pp
- threshold scale ×{scale:.2f}
- single-seed decisive threshold **{decisive_pp:.3f} pp**
- MDE at 5 seeds **{mde5_pp if mde5_pp is None else round(mde5_pp, 3)} pp**

Rule: `sd > 0.4 pp` multiplies every pp threshold by `sd/0.4`; a single-seed
contrast is decisive only if `|Δ| ≥ 0.8 pp` scaled; otherwise it is “not alive
at pilot scale”.
""")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
