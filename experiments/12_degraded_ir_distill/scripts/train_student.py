#!/usr/bin/env python3
"""Train one experiment-12 student arm.

    python scripts/train_student.py --arm b --seed 0 --epochs 100

Run directory: ``runs/<arm>_<student>_s<k>_e<N>``.  Resumes from its own
``weights/last.pt`` (and ``kd_state.pt``) in place; exits 0 when ``DONE`` exists
or the checkpoint is complete (``epoch < 0``), so the chain can always re-run a
command.  A missing teacher/checkpoint exits 4 (blocked, needs a human).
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

from dirkd import tcorrupt_shim as tc  # noqa: E402
from dirkd import paths  # noqa: E402
from dirkd.arms import get_arm, resolve_teacher_role  # noqa: E402
from dirkd.trainer import DegradedKDTrainer  # noqa: E402

E00_EPOCHS = 100
E00_LRF = 0.01
E00_WARMUP = 3.0


def prefix_lrf(epochs: int) -> float:
    """E00's per-epoch LR slope for a shorter prefix schedule (09 launcher)."""
    if epochs >= E00_EPOCHS:
        return E00_LRF
    span = max(1.0, epochs - E00_WARMUP)
    return 1.0 - (1.0 - E00_LRF) * span / (E00_EPOCHS - E00_WARMUP)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def code_state() -> dict:
    files = sorted((EXP / "src" / "dirkd").rglob("*.py")) + [
        EXP / "scripts" / "train_student.py"]
    return {
        "git_head": git_sha(),
        "files": {str(p.relative_to(EXP)): sha256(p) for p in files if p.exists()},
        "params_sha": tc.PARAMS_SHA, "tcorrupt": tc.describe(),
        "python": sys.executable,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def teacher_for(role: str, seed: int, override: str | None) -> Path:
    if override:
        return Path(override).resolve()
    role = resolve_teacher_role(role, seed)
    if role == "none":
        raise ValueError("arm has no teacher")
    if role == "e00":
        return paths.ref_e00()
    if role == "e14":
        return paths.ref_e14()
    if role == "e30":
        return paths.ref_e30()
    if role == "dual_ir":
        return paths.dual_ir_teacher()
    if role == "yolo12m_seen":
        return paths.run_dir("f1_teacher_yolo12m_s0_e100") / "weights" / "best.pt"
    if role.startswith("arm_a_seed"):
        k = role.rsplit("seed", 1)[1]
        return paths.run_dir(f"a_yolo12s_s{k}_e100") / "weights" / "best.pt"
    if role.startswith("arm_b_seed"):
        k = role.rsplit("seed", 1)[1]
        return paths.run_dir(f"b_yolo12s_s{k}_e100") / "weights" / "best.pt"
    raise ValueError(f"unknown teacher role {role!r}")


def student_ckpt(name: str) -> Path:
    p = REPO / "models" / "pretrained" / f"{name}.pt"
    if not p.exists():
        print(f"[train_student] BLOCKED: missing student checkpoint {p}. "
              "Run bootstrap_node.py --download or copy it in.", file=sys.stderr)
        raise SystemExit(4)
    return p


def meta_signature(meta: dict) -> tuple:
    """Configuration fingerprint for duplicate detection (not just the name)."""
    arm = meta.get("arm") or {}
    fams = meta.get("families") or []
    return (arm.get("id"), meta.get("student"), meta.get("seed"),
            meta.get("epochs_requested"), meta.get("close_mosaic"),
            meta.get("lambda_scale"), meta.get("val_protocol"),
            tuple(fams), meta.get("teacher_sha256"))


def duplicate_run(name: str, sig: tuple) -> Path | None:
    """A completed run with the same *configuration* elsewhere?"""
    for ref in paths.RUNS.glob("*/ref_meta.json"):
        if ref.parent.name == name:
            continue
        if not (ref.parent / "DONE").exists():
            continue
        try:
            d = json.loads(ref.read_text())
        except Exception:
            continue
        if meta_signature(d) == sig:
            return ref.parent
    return None


def ledger(row: dict) -> None:
    p = EXP / "logs" / "run_ledger.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(row) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--close-mosaic", type=int, default=10,
                    help="close mosaic this many epochs before the end (10 is "
                         "the pinned recipe; 0 for the E00 prefix identity check)")
    ap.add_argument("--student", default="yolo12s",
                    choices=["yolo12n", "yolo12s", "yolo12m", "yolo26n", "yolo26s"])
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--probe-path", default=None)
    ap.add_argument("--lambda-scale", type=float, default=1.0)
    ap.add_argument("--families", default=None,
                    help="comma-separated training families (default: tc.SEEN)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--rgb-yaml", default=None)
    ap.add_argument("--project", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None,
                    help="Ultralytics device (e.g. 0, cpu). Default: auto")
    ap.add_argument("--val-protocol", default="mixed_seen_val",
                    choices=["mixed_seen_val", "clean"])
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--allow-duplicate", action="store_true",
                    help="allow a second completed run with the same signature")
    args = ap.parse_args()

    if tc.IS_STUB:
        if __import__("os").environ.get("DIRKD_ALLOW_STUB") != "1":
            print("[train_student] BLOCKED: DIRKD_TCORRUPT=stub. Runs trained "
                  "against the stub are never reported. Unset it (or set "
                  "DIRKD_ALLOW_STUB=1 for a throwaway test).", file=sys.stderr)
            raise SystemExit(4)
        print("[train_student] WARNING: running against the corruption STUB; "
              "this run must never be reported.", file=sys.stderr)

    arm = get_arm(args.arm)
    name = args.name or f"{arm.id}_{args.student}_s{args.seed}_e{args.epochs}"
    run = paths.run_dir(name)
    done = run / "DONE"
    last = run / "weights" / "last.pt"
    if done.exists():
        print(f"[train_student] {name}: DONE exists; nothing to do")
        return
    if last.exists():
        import torch
        try:
            ck = torch.load(last, map_location="cpu", weights_only=False)
        except Exception as exc:
            print(f"[train_student] BLOCKED: cannot load {last}: {exc}. "
                  "Refusing to overwrite it; ask a human to inspect it.",
                  file=sys.stderr)
            raise SystemExit(4)
        if int(ck.get("epoch", -1)) < 0:
            done.write_text("completed-checkpoint\n")
            print(f"[train_student] {name}: completed checkpoint (epoch=-1); nothing to do")
            return
    run = paths.run_dir(name)
    done = run / "DONE"
    last = run / "weights" / "last.pt"
    data = Path(args.data) if args.data else paths.data_yaml("dv_ir")
    rgb_yaml = Path(args.rgb_yaml) if args.rgb_yaml else paths.data_yaml("dv_rgb")
    project = Path(args.project) if args.project else paths.RUNS
    student = student_ckpt(args.student)
    if arm.teacher is not None:
        teacher = teacher_for(arm.teacher_role, args.seed, args.teacher_ckpt)
        if not teacher.exists():
            print(f"[train_student] BLOCKED: teacher for arm {arm.id} not found: "
                  f"{teacher}", file=sys.stderr)
            raise SystemExit(4)
    else:
        teacher = None
    probe = Path(args.probe_path) if args.probe_path else None
    if arm.probe and (probe is None or not probe.exists()):
        print(f"[train_student] BLOCKED: arm {arm.id} needs a fitted probe "
              f"(got {probe})", file=sys.stderr)
        raise SystemExit(4)

    families = (tuple(f.strip() for f in args.families.split(",") if f.strip())
                if args.families else None)
    lrf = prefix_lrf(args.epochs)

    arm_d = arm.as_dict()
    teacher_sha = sha256(teacher) if teacher else None
    sig = (arm.id, args.student, args.seed, args.epochs, args.close_mosaic,
           args.lambda_scale, args.val_protocol,
           tuple(families) if families else tuple(tc.SEEN), teacher_sha)
    dup = duplicate_run(name, sig)
    if dup is not None and not args.allow_duplicate:
        print(f"[train_student] BLOCKED: a completed run with the same "
              f"configuration already exists: {dup}. Pass --allow-duplicate "
              f"to run it again.", file=sys.stderr)
        raise SystemExit(4)
    run.mkdir(parents=True, exist_ok=True)
    ledger({"event": "start", "name": name, "signature": list(sig),
            "git_sha": git_sha(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    code = code_state()
    (run / "code_state.json").write_text(json.dumps(code, indent=1) + "\n")
    probe_sha = sha256(probe) if probe else None
    _rgb_yaml = str(rgb_yaml)

    class RunTrainer(DegradedKDTrainer):
        arm_id = arm.id
        views = arm.views
        corrupt = arm.corrupt
        teacher_kind = arm.teacher
        teacher_ckpt = str(teacher) if teacher else None
        ref_ckpt = str(paths.ref_e00())
        probe_path = str(probe) if probe else None
        placebo = arm.placebo
        rho_mode = arm.rho_mode
        decomposed = arm.decomposed
        feat_decay = arm.feat_decay
        feat_levels = arm.feat_levels
        lambda_feat = arm.lambda_feat
        lambda_score = arm.lambda_score
        lambda_box = arm.lambda_box
        lambda_pres = arm.lambda_pres
        lambda_comp = arm.lambda_comp
        lambda_scale = args.lambda_scale
        train_families = families
        p_clean = 0.5
        val_protocol = args.val_protocol
        run_seed = args.seed
        student_name = args.student
        rgb_yaml = _rgb_yaml

    import torch
    from ultralytics import YOLO

    resume = last.exists()
    model = YOLO(str(last) if resume else str(student))
    kw = dict(
        trainer=RunTrainer, data=str(data), epochs=args.epochs,
        patience=args.epochs, batch=args.batch, imgsz=args.imgsz,
        seed=args.seed, workers=args.workers, deterministic=True,
        project=str(project), name=name, exist_ok=True,
        val=True, save=True, cache=False, close_mosaic=args.close_mosaic,
        optimizer="MuSGD", lr0=0.01, lrf=lrf, momentum=0.937,
        weight_decay=5e-4, warmup_epochs=E00_WARMUP,
        warmup_momentum=0.8, warmup_bias_lr=0.1,
        augmentations=[], fraction=args.fraction,
    )
    if args.device:
        kw["device"] = args.device
    if resume:
        kw["resume"] = True

    gpu = (torch.cuda.get_device_name(0)
           if (torch.cuda.is_available() and str(args.device) != "cpu") else "cpu")
    r = paths.r_factor()
    t0 = time.time()
    print(f"[train_student] {'RESUME' if resume else 'START'} {name} "
          f"arm={arm.id} views={arm.views} corrupt={arm.corrupt} "
          f"teacher={arm.teacher} probe={bool(probe)} "
          f"epochs={args.epochs} lrf={lrf:.5f} seed={args.seed}", flush=True)
    model.train(**kw)
    wall = time.time() - t0

    kd_summary = {}
    kd_csv = run / "kd_log.csv"
    if kd_csv.exists():
        import csv
        import numpy as np
        rows = list(csv.DictReader(kd_csv.open()))
        if rows:
            vals = [float(x["kd_over_det"]) for x in rows]
            kd_summary = {"median": float(np.median(vals)),
                          "p90": float(np.percentile(vals, 90)),
                          "n": len(vals)}

    best_val = None
    csv_path = run / "results.csv"
    if csv_path.exists():
        import csv
        rows = list(csv.DictReader(csv_path.open()))
        if rows:
            best_val = max(float(x["metrics/mAP50-95(B)"]) for x in rows)

    meta = {
        "name": name, "arm": arm_d, "seed": args.seed,
        "student": args.student, "student_ckpt": str(student),
        "student_sha256": sha256(student),
        "teacher_ckpt": str(teacher) if teacher else None,
        "teacher_sha256": teacher_sha, "probe_path": str(probe) if probe else None,
        "probe_sha256": probe_sha,
        "data": str(data), "rgb_yaml": str(rgb_yaml),
        "epochs_requested": args.epochs, "patience": args.epochs,
        "batch": args.batch, "imgsz": args.imgsz, "workers": args.workers,
        "resumed": resume, "optimizer": "MuSGD", "lr0": 0.01, "lrf": lrf,
        "momentum": 0.937, "weight_decay": 5e-4, "warmup_epochs": E00_WARMUP,
        "warmup_bias_lr": 0.1, "close_mosaic": args.close_mosaic,
        "augmentations": [], "fraction": args.fraction,
        "lambda_scale": args.lambda_scale, "val_protocol": args.val_protocol,
        "families": list(families) if families else list(tc.SEEN),
        "params_sha": tc.PARAMS_SHA, "tcorrupt": tc.describe(),
        "gpu": gpu, "r": r, "git_sha": git_sha(),
        "device": args.device or "auto", "imgsz": args.imgsz,
        "stub": bool(tc.IS_STUB),
        "code_state": code["files"],
        "kd_over_det": kd_summary, "best_val_mAP50_95": best_val,
        "wall_h": round(wall / 3600, 3),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (run / "ref_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    done.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    ledger({"event": "done", "name": name, "signature": list(sig),
            "git_sha": git_sha(), "wall_h": round(wall / 3600, 3),
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"[train_student] DONE {name} in {wall/3600:.2f} h; best val {best_val}; "
          f"kd/det median {kd_summary.get('median')}")


if __name__ == "__main__":
    main()
