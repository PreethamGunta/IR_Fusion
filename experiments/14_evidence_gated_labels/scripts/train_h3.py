#!/usr/bin/env python3
"""Experiment-14 H3 launcher: evidence-gated fine-tune of E00 on corrupted IR."""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP12 = REPO / "experiments" / "12_degraded_ir_distill"
EXP13 = REPO / "experiments" / "13_evidence_budget"
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(EXP12 / "src"))
sys.path.insert(0, str(EXP13 / "src"))

from elabels import NC, upstream  # noqa: E402
from elabels.trainer import GatedTrainer  # noqa: E402
from dirkd import tcorrupt_shim as tc  # noqa: E402
from dirkd.arms import get_arm  # noqa: E402
from dirkd import paths as dpaths  # noqa: E402


def _load_train_student():
    spec = importlib.util.spec_from_file_location(
        "train_student", EXP12 / "scripts" / "train_student.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ts = _load_train_student()


def _first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def _read_dstar(path: Path) -> tuple[float, dict]:
    raw = json.loads(path.read_text())
    for k in ("d_star_fast", "d_star", "dstar"):
        if k in raw and raw[k] is not None:
            return float(raw[k]), raw
    raise SystemExit(f"BLOCKED: no d_star_fast in {path}")


def _verify_sha(json_path: Path) -> None:
    side = Path(str(json_path) + ".sha256")
    if not side.exists():
        return
    want = side.read_text().strip().split()[0]
    got = ts.sha256(json_path)
    if got != want:
        raise SystemExit(f"BLOCKED: {json_path} sha256 mismatch ({got[:12]} != {want[:12]})")


def _gate_summary(stats_dir: Path) -> dict:
    rows = []
    for f in sorted(glob.glob(str(stats_dir / "w*.csv"))):
        with open(f) as fh:
            rows.extend(list(csv.DictReader(fh)))
    if not rows:
        return {}
    n = sum(int(r["n"]) for r in rows)
    n_ign = sum(int(r["n_ignored"]) for r in rows)
    n_soft = sum(int(r["n_soft"]) for r in rows)
    by_sev: dict[str, dict] = {}
    for r in rows:
        s = r["sev"]
        d = by_sev.setdefault(s, {"n": 0, "ign": 0, "soft": 0})
        d["n"] += int(r["n"]); d["ign"] += int(r["n_ignored"]); d["soft"] += int(r["n_soft"])
    return {
        "boxes": n,
        "ignored_share": n_ign / max(n, 1),
        "soft_share": n_soft / max(n, 1),
        "median_d_fast": float(np.median([float(r["median_d_fast"]) for r in rows])),
        "by_severity": {k: {"n": v["n"], "ignored": v["ign"] / max(v["n"], 1),
                           "soft": v["soft"] / max(v["n"], 1)} for k, v in by_sev.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=["plain", "soft", "random", "gated"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--d-star-json", default=None)
    ap.add_argument("--d-star", type=float, default=None)
    ap.add_argument("--d-star-scale", type=float, default=1.0)
    ap.add_argument("--kd-arm", default="none", choices=["none", "b", "e"])
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--probe-path", default=None)
    ap.add_argument("--corrupt", dest="corrupt", action="store_true", default=True)
    ap.add_argument("--no-corrupt", dest="corrupt", action="store_false")
    ap.add_argument("--families", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--project", default=None)
    ap.add_argument("--val-protocol", default="mixed_seen_val", choices=["mixed_seen_val", "clean"])
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--lrf", type=float, default=0.1)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--close-mosaic", type=int, default=5)
    ap.add_argument("--student", default="yolo12s")
    ap.add_argument("--allow-duplicate", action="store_true")
    args = ap.parse_args()

    if tc.IS_STUB and os.environ.get("DIRKD_ALLOW_STUB") != "1":
        print("BLOCKED: DIRKD_TCORRUPT=stub (runs against the stub are never reported)",
              file=sys.stderr)
        raise SystemExit(4)
    upstream.check_pins(strict=True)

    name = args.name or f"h3_{args.policy}_s{args.seed}_e{args.epochs}"
    project = Path(args.project) if args.project else EXP / "runs"
    run = project / name
    done = run / "DONE"
    last = run / "weights" / "last.pt"
    if done.exists():
        print(f"[train_h3] {name}: DONE exists; nothing to do")
        return 0
    if last.exists():
        import torch
        try:
            ck = torch.load(last, map_location="cpu", weights_only=False)
        except Exception as exc:
            print(f"[train_h3] BLOCKED: cannot load {last}: {exc}", file=sys.stderr)
            raise SystemExit(4)
        if int(ck.get("epoch", -1)) < 0:
            done.write_text("completed-checkpoint\n")
            print(f"[train_h3] {name}: completed checkpoint; nothing to do")
            return 0

    # d* resolution
    d_star_used = 0.0
    d_star_src = None
    d_star_src_sha = None
    if args.policy in ("gated", "random"):
        if args.d_star_json:
            p = Path(args.d_star_json)
            _verify_sha(p)
            d_star_used, _ = _read_dstar(p)
            d_star_src = str(p)
            d_star_src_sha = ts.sha256(p)
        elif args.d_star is not None:
            if not name.startswith("smoke"):
                print("BLOCKED: --d-star is only allowed for smoke* names", file=sys.stderr)
                raise SystemExit(2)
            d_star_used = float(args.d_star)
            d_star_src = "arg"
        else:
            print("BLOCKED: gated/random need --d-star-json or --d-star", file=sys.stderr)
            raise SystemExit(4)
        d_star_used *= args.d_star_scale

    init = Path(args.init) if args.init else _first_existing([
        EXP12 / "refs" / "e00_ir" / "weights" / "best.pt",
        REPO / "experiments" / "09_graph_fusion" / "runs" / "e00_ir" / "weights" / "best.pt"])
    data = Path(args.data) if args.data else _first_existing([
        EXP12 / "configs" / "dv_ir.yaml",
        REPO / "experiments" / "09_graph_fusion" / "configs" / "dronevehicle_v2_ir.yaml"])
    if init is None or not init.exists():
        print("BLOCKED: init checkpoint not found", file=sys.stderr)
        raise SystemExit(4)
    if data is None or not data.exists():
        print("BLOCKED: data yaml not found", file=sys.stderr)
        raise SystemExit(4)

    arm = get_arm(args.kd_arm) if args.kd_arm != "none" else None
    views = "c"
    teacher = None
    if arm is not None:
        views = arm.views
        teacher = (Path(args.teacher_ckpt) if args.teacher_ckpt
                   else ts.teacher_for(arm.teacher_role, args.seed, None))
        if not teacher.exists():
            print(f"BLOCKED: teacher {teacher} not found", file=sys.stderr)
            raise SystemExit(4)
    probe = Path(args.probe_path) if args.probe_path else None
    if args.kd_arm == "e" and (probe is None or not probe.exists()):
        print("BLOCKED: --kd-arm e needs --probe-path", file=sys.stderr)
        raise SystemExit(4)

    families = (tuple(f.strip() for f in args.families.split(",") if f.strip())
                if args.families else None)
    sig = (args.policy, args.student, args.seed, args.epochs, args.close_mosaic,
           args.d_star_scale, args.kd_arm, args.val_protocol, round(d_star_used, 6),
           d_star_src_sha, ts.sha256(teacher) if teacher else None)
    dup = ts.duplicate_run(name, sig)
    if dup is not None and not args.allow_duplicate:
        print(f"[train_h3] BLOCKED: duplicate run {dup}", file=sys.stderr)
        raise SystemExit(4)
    run.mkdir(parents=True, exist_ok=True)
    code = ts.code_state()
    (run / "code_state.json").write_text(json.dumps(code, indent=1) + "\n")
    ts.ledger({"event": "start", "name": name, "signature": list(sig),
               "git_sha": ts.git_sha(),
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

    class RunTrainer(GatedTrainer):
        policy = args.policy
        d_star = float(d_star_used)
        nc = NC
        arm_id = "h3_" + args.policy
        views = views
        corrupt = bool(args.corrupt)
        teacher_kind = arm.teacher if arm is not None else None
        teacher_ckpt = str(teacher) if teacher else None
        ref_ckpt = str(dpaths.ref_e00())
        probe_path = str(probe) if probe else None
        lambda_feat = arm.lambda_feat if arm is not None else 0.0
        lambda_score = arm.lambda_score if arm is not None else 0.0
        lambda_box = arm.lambda_box if arm is not None else 0.0
        train_families = families
        p_clean = 0.5
        val_protocol = args.val_protocol
        run_seed = args.seed
        student_name = args.student
        rgb_yaml = None

    import torch
    from ultralytics import YOLO
    resume = last.exists()
    model = YOLO(str(last) if resume else str(init))
    kw = dict(trainer=RunTrainer, data=str(data), epochs=args.epochs,
              patience=args.epochs, batch=args.batch, imgsz=args.imgsz,
              seed=args.seed, workers=args.workers, deterministic=True,
              project=str(project), name=name, exist_ok=True, val=True, save=True,
              cache=False, plots=False, close_mosaic=args.close_mosaic,
              optimizer="MuSGD", lr0=args.lr0, lrf=args.lrf, momentum=0.937,
              weight_decay=5e-4, warmup_epochs=args.warmup_epochs,
              warmup_momentum=0.8, warmup_bias_lr=0.01, cos_lr=False,
              augmentations=[], fraction=args.fraction)
    if args.device:
        kw["device"] = args.device
    if resume:
        kw["resume"] = True
    t0 = time.time()
    print(f"[train_h3] {'RESUME' if resume else 'START'} {name} policy={args.policy} "
          f"d_star={d_star_used:.4f} views={views} seed={args.seed}", flush=True)
    model.train(**kw)
    wall = time.time() - t0

    gate_summary = _gate_summary(run / "gate_stats")
    best_val = None
    csvp = run / "results.csv"
    if csvp.exists():
        rows = list(csv.DictReader(csvp.open()))
        if rows:
            best_val = max(float(x["metrics/mAP50-95(B)"]) for x in rows)
    meta = {"name": name, "policy": args.policy, "seed": args.seed,
            "student": args.student, "init": str(init), "init_sha256": ts.sha256(init),
            "d_star_used": d_star_used, "d_star_source": d_star_src,
            "d_star_source_sha256": d_star_src_sha, "d_star_scale": args.d_star_scale,
            "kd_arm": args.kd_arm, "teacher_ckpt": str(teacher) if teacher else None,
            "probe_path": str(probe) if probe else None, "corrupt": bool(args.corrupt),
            "views": views, "families": list(families) if families else list(tc.SEEN),
            "epochs": args.epochs, "batch": args.batch, "imgsz": args.imgsz,
            "workers": args.workers, "optimizer": "MuSGD", "lr0": args.lr0,
            "lrf": args.lrf, "close_mosaic": args.close_mosaic,
            "warmup_epochs": args.warmup_epochs, "val_protocol": args.val_protocol,
            "params_sha": tc.PARAMS_SHA, "tcorrupt": tc.describe(),
            "upstream_pin": upstream.describe(), "gate_summary": gate_summary,
            "best_val_mAP50_95": best_val, "wall_h": round(wall / 3600, 3),
            "code_state": code["files"], "stub": bool(tc.IS_STUB),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (run / "ref_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    done.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    ts.ledger({"event": "done", "name": name, "git_sha": ts.git_sha(),
               "wall_h": round(wall / 3600, 3),
               "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(f"[train_h3] DONE {name} in {wall/3600:.2f} h; "
          f"ignored_share={gate_summary.get('ignored_share')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
