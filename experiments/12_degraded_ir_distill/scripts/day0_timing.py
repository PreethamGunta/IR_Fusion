#!/usr/bin/env python3
"""Day-0: existing tests, GPU timing and ``r = t_node / 2.4 min``.

Runs the 09/10 test suites (recording the counts) and a 2-epoch E00 through the
*unchanged* 09 launcher.  ``t_node`` is the wall time of the second epoch
(``results.csv`` time difference); ``r = t_node / 144 s``.

Writes ``logs/timing.json``, ``logs/tests.txt`` and ``logs/day0_done``.
Run inside a SLURM allocation.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
PY = sys.executable


def tests() -> dict:
    """Run each legacy suite from its own directory with its src on sys.path.

    Some 09 tests import ``gfyolo``/``eval`` from ``EXP09/src`` and use relative
    ``configs/`` paths; running them from the repo root (or without
    ``PYTHONPATH``) gives collection errors for cwd/import reasons only.
    """
    out = {}
    chunks = []
    rc_all = 0
    for name in ("09_graph_fusion", "10_ir_distillation"):
        exp = REPO / "experiments" / name
        env = os.environ.copy()
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{exp / 'src'}:{exp}" + (f":{prev}" if prev else "")
        cmd = [PY, "-m", "pytest", "tests", "-q"]
        p = subprocess.run(cmd, cwd=exp, env=env, capture_output=True, text=True)
        rc_all = max(rc_all, p.returncode)
        summary = (p.stdout.strip().splitlines() or [""])[-1]
        out[name] = {"returncode": p.returncode, "summary": summary}
        chunks.append(f"## {name}\n$ {' '.join(cmd)}\n\n{p.stdout}\n{p.stderr}")
    (EXP / "logs" / "tests.txt").write_text("\n\n".join(chunks))
    return {"returncode": rc_all, "suites": out,
            "quarantined_v1_note": "test_unified.py failures are quarantined"}


def timing(project: Path | None = None, name: str = "timing_e00",
           reuse_ok: bool = False) -> dict:
    import torch

    project = project or (EXP / "runs")
    cmd = [PY, str(REPO / "experiments/09_graph_fusion/scripts/train_unified_v2.py"),
           "--name", name, "--mode", "ir",
           "--data", "configs/dronevehicle_v2_ir.yaml",
           "--epochs", "2", "--close-mosaic", "0", "--patience", "100",
           "--workers", "8", "--project", str(project)]
    csv_path = project / name / "results.csv"
    reuse = False
    wall = 0.0
    if reuse_ok and csv_path.exists():
        rows = list(csv.DictReader(csv_path.open()))
        reuse = len(rows) >= 2 and int(rows[-1]["epoch"]) >= 2
    if not reuse:
        t0 = time.time()
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        wall = time.time() - t0
        (EXP / "logs" / "timing_run.txt").write_text(p.stdout + "\n" + p.stderr)
        if p.returncode != 0:
            return {"ok": False, "returncode": p.returncode}
    rows = list(csv.DictReader((project / name / "results.csv").open()))
    if len(rows) < 2:
        return {"ok": False, "reason": f"{len(rows)} epochs in results.csv"}
    t1, t2 = float(rows[0]["time"]), float(rows[1]["time"])
    t_node = t2 - t1
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"ok": True, "gpu": gpu, "t_node_s": t_node,
            "t_epoch1_s": t1, "t_epoch2_s": t2,
            "r": t_node / 144.0, "wall_s": wall,
            "epochs": int(rows[-1]["epoch"]),
            "compute_cap": list(torch.cuda.get_device_capability(0))
            if torch.cuda.is_available() else None}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="Day-0 tests and 2-epoch E00 timing (run inside SLURM).")
    ap.add_argument("--project", default=None,
                    help="run root (default: experiments/12.../runs)")
    ap.add_argument("--name", default="timing_e00")
    ap.add_argument("--reuse", action="store_true",
                    help="reuse an existing complete results.csv")
    ap.add_argument("--tests-only", action="store_true",
                    help="only run the 09/10 suites and write logs/tests.txt")
    args = ap.parse_args()

    (EXP / "logs").mkdir(parents=True, exist_ok=True)
    if args.tests_only:
        out = tests()
        print(json.dumps(out, indent=1))
        return
    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "host": os.uname().nodename, "tests": tests()}
    out["timing"] = timing(Path(args.project) if args.project else EXP / "runs",
                           args.name, args.reuse)
    if out["timing"].get("ok") and (EXP / "logs" / "timing.json").exists():
        old = json.loads((EXP / "logs" / "timing.json").read_text())
        for k in ("t_kd_s", "t_kd_over_reference"):
            if k in old:
                out[k] = old[k]
    (EXP / "logs" / "timing.json").write_text(json.dumps(out, indent=1) + "\n")
    (EXP / "logs" / "day0_done").write_text("ok\n")
    print(json.dumps(out, indent=1))
    if not out["timing"].get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
