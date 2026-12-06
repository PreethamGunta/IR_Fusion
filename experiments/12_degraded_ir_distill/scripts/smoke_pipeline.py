#!/usr/bin/env python3
"""End-to-end CPU smoke test for experiment 12 (run before the GPU queue).

It proves, without touching a GPU allocation, that

1. the unit tests pass (views, losses/trainer, probe, queue, math),
2. the *real* trainer runs a 1-epoch clean-arm (`gt`) and a 1-epoch
   clean-IR-teacher KD arm (`b`) on a 24-frame dataset at imgsz 128,
3. `ref_meta.json`, `DONE`, `kd_log.csv` and a stock `best.pt` are produced,
4. a second invocation short-circuits on `DONE` (resume contract),
5. the generated queue passes a dry-run (every require exists or is produced
   by another item; no hardcoded paths),
6. no tracked code/queue file contains a machine-specific absolute path.

    python experiments/12_degraded_ir_distill/scripts/bootstrap_node.py --pin-node X
    python experiments/12_degraded_ir_distill/scripts/smoke_pipeline.py

Exit code 0 = everything is ready for the GPU queue.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
PY = sys.executable
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(EXP / "scripts"))
import queue_runner as qr  # noqa: E402

ENV = {**os.environ, **qr.env_map(), "DIRKD_KD_LOG_EVERY": "1"}
ENV["PYTHONPATH"] = f"{EXP / 'src'}:{ENV.get('PYTHONPATH', '')}"
# The smoke is CPU-only.  Hide the GPU entirely so a site daemon that kills
# non-srun GPU processes cannot see (or kill) it while a user job is running.
ENV["CUDA_VISIBLE_DEVICES"] = ""
SMOKE = EXP / "logs" / "smoke"
STAMP = time.strftime("%H%M%S")


def log(msg: str) -> None:
    print(f"[smoke] {msg}", flush=True)


def run(cmd: list[str], name: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    SMOKE.mkdir(parents=True, exist_ok=True)
    log("$ " + " ".join(cmd))
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(REPO), env=ENV, capture_output=True, text=True,
                       timeout=timeout)
    with (SMOKE / f"{name}.log").open("a") as f:
        f.write(f"\n\n### {time.strftime('%Y-%m-%dT%H:%M:%S')} "
                f"$ {' '.join(cmd)}\n\n{p.stdout}\n{p.stderr}")
    log(f"  exit {p.returncode} in {time.time() - t0:.1f}s -> {name}.log")
    return p


def tiny_data(n: int = 24) -> Path:
    root = EXP / "logs" / "tiny_dv"
    if (root / "ir" / "images" / "train").exists():
        return root
    dv = Path(ENV["DV_ROOT"])
    for mod in ("ir", "rgb"):
        for split in ("train", "val", "test"):
            (root / mod / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / mod / "labels" / split).mkdir(parents=True, exist_ok=True)
        imgs = sorted((dv / mod / "images" / "train").glob("*.jpg"))[:n]
        for i, img in enumerate(imgs):
            split = "train" if i < n - 4 else "val"
            shutil.copy2(img, root / mod / "images" / split / img.name)
            lab = dv / mod / "labels" / "train" / f"{img.stem}.txt"
            if lab.exists():
                shutil.copy2(lab, root / mod / "labels" / split / lab.name)
    names = ("nc: 5\nnames:\n  0: car\n  1: truck\n  2: bus\n  3: van\n"
             "  4: freight_car\n")
    for mod in ("ir", "rgb"):
        (root / f"{mod}.yaml").write_text(
            f"path: {root / mod}\ntrain: images/train\nval: images/val\n"
            f"test: images/val\n\n{names}")
    return root


def check_training(name: str, *, kd: bool) -> list[str]:
    fails = []
    run_dir = EXP / "runs" / name
    for required in ("ref_meta.json", "DONE", "weights/best.pt", "results.csv"):
        if not (run_dir / required).exists():
            fails.append(f"{name}: missing {required}")
    meta_p = run_dir / "ref_meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        for key in ("arm", "seed", "params_sha", "tcorrupt", "git_sha",
                    "kd_over_det", "stub"):
            if key not in meta:
                fails.append(f"{name}: ref_meta missing {key}")
        if meta.get("stub"):
            fails.append(f"{name}: trained against the stub")
    csv_p = run_dir / "results.csv"
    if csv_p.exists():
        import csv
        rows = list(csv.DictReader(csv_p.open()))
        if not rows:
            fails.append(f"{name}: empty results.csv")
        for r in rows:
            for k, v in r.items():
                if k in ("epoch",):
                    continue
                try:
                    if not float(v) == float(v):  # NaN
                        fails.append(f"{name}: NaN in {k}")
                except ValueError:
                    pass
    if kd:
        kd_p = run_dir / "kd_log.csv"
        if not kd_p.exists():
            fails.append(f"{name}: kd_log.csv not written")
        else:
            import csv
            rows = list(csv.DictReader(kd_p.open()))
            if not rows:
                fails.append(f"{name}: kd_log.csv has no rows")
            for r in rows:
                for k in ("det", "kd_total", "kd_over_det"):
                    v = float(r[k])
                    if not (v == v):
                        fails.append(f"{name}: NaN {k}")
                if float(r["det"]) <= 0:
                    fails.append(f"{name}: non-positive det")
    log_p = SMOKE / f"train_{name}.log"
    text = log_p.read_text() if log_p.exists() else ""
    if "backgrounds" not in text:
        fails.append(f"{name}: training log has no 'backgrounds' line")
    # stock checkpoint, 3-channel
    try:
        import torch
        from ultralytics import YOLO
        y = YOLO(str(run_dir / "weights" / "best.pt"))
        assert int(y.model.model[-1].nc) == 5
        with torch.no_grad():
            out = y.model(torch.zeros(1, 3, 128, 128))
        assert out is not None
        for m in y.model.modules():
            if m.__class__.__name__ in {"KDLosses", "FeatureKD", "LevelProbe",
                                        "DecomposedKDScaled"}:
                fails.append(f"{name}: dirkd module leaked into best.pt")
                break
    except Exception as exc:
        fails.append(f"{name}: best.pt not a stock 3-channel model: {exc}")
    return fails


def main() -> None:
    SMOKE.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    results: dict[str, tuple[bool, str]] = {}
    fails: list[str] = []
    skips: list[str] = []

    def record(name, ok, detail=""):
        results[name] = (bool(ok), detail)
        log(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")
        if not ok:
            fails.append(f"{name}: {detail}")

    # 0. environment ----------------------------------------------------
    try:
        import dirkd  # noqa: F401
        from dirkd import tcorrupt_shim as tc
        record("tcorrupt", not tc.IS_STUB,
               f"{tc.SOURCE} api={tc.API_VERSION} frozen={tc.API_FROZEN}")
    except Exception as exc:
        record("tcorrupt", False, str(exc))

    import importlib
    missing = []
    for mod, pin in (("pycocotools", "pycocotools==2.0.11"),
                     ("av", "av==18.1.1")):
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pin)
    record("eval_deps", not missing,
           "ok" if not missing else f"missing: pip install {' '.join(missing)}")

    tiny = None
    try:
        tiny = tiny_data()
        record("tiny_data", True, str(tiny))
    except Exception as exc:
        record("tiny_data", False, str(exc))

    # 1. unit tests ------------------------------------------------------
    p = run([PY, "-m", "pytest", str(EXP / "tests"), "-q"], "pytest")
    record("unit_tests", p.returncode == 0,
           (p.stdout.strip().splitlines() or [""])[-1])

    # 2. real trainer, CPU, 1 epoch -------------------------------------
    common = [PY, str(EXP / "scripts" / "train_student.py"), "--seed", "0",
              "--epochs", "1", "--student", "yolo12n", "--batch", "2",
              "--imgsz", "128", "--workers", "0", "--device", "cpu",
              "--allow-duplicate"]
    if tiny is not None:
        common += ["--data", str(tiny / "ir.yaml"),
                   "--rgb-yaml", str(tiny / "rgb.yaml")]
        p = run(common + ["--arm", "gt", "--name", f"smoke_cpu_gt_{STAMP}"],
                f"train_smoke_cpu_gt_{STAMP}")
        record("train_gt_cpu", p.returncode == 0, f"exit {p.returncode}")
        if p.returncode == 0:
            f = check_training(f"smoke_cpu_gt_{STAMP}", kd=False)
            record("checks_gt", not f, "; ".join(f) if f else "ok")

        cmd_b = common + ["--arm", "b", "--name", f"smoke_cpu_b_{STAMP}"]
        p = run(cmd_b, f"train_smoke_cpu_b_{STAMP}")
        record("train_b_cpu", p.returncode == 0, f"exit {p.returncode}")
        if p.returncode == 0:
            f = check_training(f"smoke_cpu_b_{STAMP}", kd=True)
            record("checks_b", not f, "; ".join(f) if f else "ok")
            p2 = run(cmd_b, f"train_smoke_cpu_b_{STAMP}_resume")
            record("resume_short_circuit",
                   p2.returncode == 0 and "DONE exists" in (p2.stdout + p2.stderr),
                   f"exit {p2.returncode}")

        # 9-channel fused teacher (E14); the path every c/d/A2 screen uses
        from dirkd import paths as dpaths
        if dpaths.ref_e14().exists():
            cmd_c = common + ["--arm", "c", "--name", f"smoke_cpu_c_{STAMP}"]
            p = run(cmd_c, f"train_smoke_cpu_c_{STAMP}", timeout=3600)
            record("train_c_cpu_9ch", p.returncode == 0, f"exit {p.returncode}")
            if p.returncode == 0:
                f = check_training(f"smoke_cpu_c_{STAMP}", kd=True)
                record("checks_c", not f, "; ".join(f) if f else "ok")
        else:
            skips.append("train_c_cpu_9ch: E14 reference missing "
                         "(c/d/A2b/A2c/Pilot A stay blocked; a/b/e/gt run)")
            log("SKIP  train_c_cpu_9ch: E14 reference missing")

    # 3. queue dry-run ---------------------------------------------------
    p = run([PY, str(EXP / "scripts" / "queue_runner.py"),
             "--queue", str(EXP / "slurm" / "queue_n2.yaml"),
             "--status", str(SMOKE / "STATUS_smoke.md"), "--dry-run"],
            "queue_dry_run")
    record("queue_dry_run", p.returncode == 0,
           (p.stdout.strip().splitlines() or [""])[-1])

    # 4. no machine-specific paths in tracked code/queue -----------------
    try:
        try:
            files = subprocess.check_output(
                ["git", "-C", str(REPO), "ls-files", "--cached", "--others",
                 "--exclude-standard", "--", "experiments/12_degraded_ir_distill"],
                text=True).splitlines()
        except Exception:
            files = [str(p.relative_to(REPO)) for p in EXP.rglob("*")
                     if p.is_file() and "__pycache__" not in p.parts
                     and p.suffix in {".py", ".yaml", ".yml", ".sbatch", ".sh"}]
        bad = []
        code_prefixes = (
            "experiments/12_degraded_ir_distill/src/",
            "experiments/12_degraded_ir_distill/scripts/",
            "experiments/12_degraded_ir_distill/slurm/",
            "experiments/12_degraded_ir_distill/tests/",
        )
        for f in files:
            # Only code/config/slurm/tests; run metadata (runs/*/args.yaml,
            # ref_meta.json) legitimately records that node's absolute paths.
            if not f.startswith(code_prefixes):
                continue
            if not f.endswith((".py", ".yaml", ".yml", ".sbatch", ".sh")):
                continue
            text = (REPO / f).read_text(errors="ignore")
            for m in re.finditer(r"/home[0-9]*/[A-Za-z0-9_.-]+/", text):
                bad.append(f"{f}: {m.group(0)}")
        record("portable_paths", not bad, "; ".join(bad[:5]) if bad else "clean")
    except Exception as exc:
        record("portable_paths", False, str(exc))

    elapsed = time.time() - t_all
    (SMOKE / "summary.json").write_text(json.dumps(
        {"elapsed_s": round(elapsed, 1),
         "results": {k: {"ok": v[0], "detail": v[1]} for k, v in results.items()}},
        indent=1) + "\n")
    print("\n[smoke] summary")
    for k, (ok, detail) in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {k:20s} {detail}")
    for s in skips:
        print(f"  SKIP  {s}")
    print(f"[smoke] total {elapsed:.1f}s; log dir {SMOKE}")
    if fails:
        print(f"[smoke] {len(fails)} FAILURES")
        raise SystemExit(1)
    print("[smoke] READY: all smoke checks passed"
          + (f" ({len(skips)} skipped)" if skips else ""))


if __name__ == "__main__":
    main()
