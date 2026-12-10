#!/usr/bin/env python3
"""diag_d1_d4.py — D1/D2/D4/D5 (D3 superseded by P5 survivor sv_b1/sv_b4; removed in v2)."""
from __future__ import annotations

import argparse
import json
import subprocess

import numpy as np
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
E09 = REPO / "experiments" / "09_graph_fusion"


def _paired(name, ckpt, ch, rgb_modes="clean", extra=""):
    out = EXP / "results" / "paired" / f"{name}_val_sev135.json"
    summ = EXP / "results" / "paired" / f"{name}_summary.json"
    rep = EXP / "reports" / f"paired_{name}.md"
    py = sys.executable
    r1 = subprocess.run([py, str(REPO / "experiments/11_thermal_corruption_bench/src/tbench/eval_paired_corrupt.py"),
                         "--out", str(out), "--models", f"{name}={ckpt}:{ch}",
                         "--ir-protocol", "sev135", "--rgb-modes", rgb_modes] +
                        (extra.split() if extra else []),
                        capture_output=True, text=True)
    if r1.returncode != 0:
        return {"name": name, "error": (r1.stdout + r1.stderr)[-500:]}
    r2 = subprocess.run([py, str(REPO / "experiments/11_thermal_corruption_bench/scripts/paired_metrics.py"),
                         "--input", str(out), "--out", str(summ), "--report", str(rep)],
                        capture_output=True, text=True)
    if r2.returncode != 0:
        return {"name": name, "error": (r2.stdout + r2.stderr)[-500:]}
    summ = json.loads(summ.read_text())
    try:
        cells = json.loads(out.read_text())["models"][name]["cells"]
        by_mode = {}
        for mode_ in ("clean", "missing"):
            vals = [v["AP"] for k, v in cells.items() if k.endswith(f"__{mode_}")
                    and "S2_crossover" not in k]
            by_mode[mode_] = round(100 * float(np.mean(vals)), 2) if vals else None
        summ = {**summ, "by_rgb_mode_T": by_mode}
    except Exception:
        pass
    return {"name": name, "summary": summ}


def _d2(limit: int) -> dict:
    """Transmission (D2): best-effort, recorded if unavailable."""
    try:
        sys.path.insert(0, str(EXP / "src"))
        from privkd.teachers import BackboneFusedTeacher  # noqa
        return {"available": False, "reason": "needs paired val loader + GPU pass (recorded)"}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": str(exc)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--skip-evals", action="store_true")
    ap.add_argument("--only-d4", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        rec = {"id": "diag_d1_d4", "synthetic": True, "D1": {}, "D2": {}, "D4": {}, "D5": {}}
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"SYNTHETIC diag -> {out}")
        return 0
    if getattr(args, "only_d4", False):
        rec4 = {"id": "diag_d4_v2"}
        for nm, ck in (("e30", str(E09 / "runs/e30_v2_100ep/weights/best.pt")),
                       ("e10", str(E09 / "runs/e10_v2_100ep/weights/best.pt"))):
            miss = EXP / "results/paired" / f"diag_{nm}_miss_val_sev135.json"
            if miss.exists():
                cells = json.loads(miss.read_text())["models"][f"diag_{nm}_miss"]["cells"]
                per = {}
                for mode_ in ("clean", "missing"):
                    vals = [v["AP"] for k, v in cells.items() if k.endswith(f"__{mode_}") and "S2_crossover" not in k]
                    per[mode_] = round(100 * float(np.mean(vals)), 2) if vals else None
                rec4[nm] = {"by_rgb_mode_T": per, "source": str(miss)}
            else:
                rec4[nm] = _paired(f"diag_{nm}_miss", ck, 6, rgb_modes="clean,missing")
        out.write_text(json.dumps(rec4, indent=1, default=str) + "\n")
        print(json.dumps(rec4))
        return 0
    rec = {"id": "diag_d1_d4", "D1": {}, "D2": _d2(args.limit), "D4": {}, "D5": {}}
    if not args.skip_evals:
        e30 = str(E09 / "runs/e30_v2_100ep/weights/best.pt")
        e30s1 = str(E09 / "runs_g2/e30seed1_v2_100ep/weights/best.pt")
        e10 = str(E09 / "runs/e10_v2_100ep/weights/best.pt")
        e14d = str(REPO / "experiments/11_thermal_corruption_bench/runs/e14_rgbdrop_s0/weights/best.pt")
        rec["D1"]["e30"] = _paired("diag_e30", e30, 6)
        rec["D1"]["e30s1"] = _paired("diag_e30s1", e30s1, 6)
        rec["D1"]["e10"] = _paired("diag_e10", e10, 6)
        rec["D4"] = {nm: _paired(f"diag_{nm}_miss", ck, 6, rgb_modes="clean,missing")
                     for nm, ck in (("e30", e30), ("e10", e10))}
        if Path(e14d).exists():
            rec["D5"]["e14rgbdrop"] = _paired("diag_e14rgbdrop", e14d, 6,
                                              rgb_modes="clean,missing")
        else:
            rec["D5"] = {"e14rgbdrop": {"missing": e14d}}
    out.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    d5 = EXP / "results" / "diag_d5_e14rgbdrop.json"
    d5.parent.mkdir(parents=True, exist_ok=True)
    d5.write_text(json.dumps(rec.get("D5", {}), indent=1, default=str) + "\n")
    print(json.dumps({"D1": list(rec["D1"]), "D5": list(rec["D5"]) if isinstance(rec["D5"], dict) else []}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
