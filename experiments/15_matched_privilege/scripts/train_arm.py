#!/usr/bin/env python3
"""One launcher for every exp-15/16 student arm (dirkd or priv trainer)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP12 = REPO / "experiments" / "12_degraded_ir_distill"
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(EXP12 / "src"))

from privkd.arms import get_arm, trainer_for  # noqa: E402
from dirkd import tcorrupt_shim as tc  # noqa: E402
from dirkd import paths as dpaths  # noqa: E402


def _load_ts():
    spec = importlib.util.spec_from_file_location(
        "train_student", EXP12 / "scripts" / "train_student.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ts = _load_ts()


def _dup(exp_dir: Path, name: str, sig: tuple):
    for ref in (exp_dir / "runs").glob("*/ref_meta.json"):
        if not (ref.parent / "DONE").exists():
            continue
        try:
            m = json.loads(ref.read_text())
        except Exception:
            continue
        if list(m.get("signature", [])) == list(sig):
            return ref.parent
    return None


def _kd_medians(run: Path) -> dict:
    """Median kd_over_det + per-part medians from kd_log.csv ({} if absent/empty)."""
    import csv as _csv
    _kdp = run / "kd_log.csv"
    if not _kdp.exists():
        return {}
    try:
        rows = list(_csv.DictReader(_kdp.open()))
    except Exception:
        return {}
    out = {}
    for _col in ("kd_over_det", "kd_feat", "kd_score", "kd_box", "kd_fscore", "kd_fbox", "kd_proxy", "kd_total"):
        _vals = [float(r[_col]) for r in rows if r.get(_col)]
        if _vals:
            out[_col] = float(np.median(_vals))
    return out


def _deploy_check(run: Path) -> dict:
    from ultralytics import YOLO
    import torch
    m = YOLO(str(run / "weights" / "best.pt"))
    net = m.model
    ch = int(net.model[0].conv.in_channels)
    _TOKENS = {"proxy", "proxies", "fused", "teacher", "kd_module", "kd_fused", "proxy_bank"}
    bad = [n for n, _ in net.named_parameters()
           if _TOKENS & set(n.replace("_", ".").split("."))]
    rec = {"first_conv_in_channels": ch, "extra_params": bad, "stock": ch == 3 and not bad}
    (run / "deploy_check.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--student", default="yolo12s")
    ap.add_argument("--exp-dir", default=str(EXP))
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--teacher-ckpt", default=None)
    ap.add_argument("--fused-ckpt", default=None)
    ap.add_argument("--probe-path", default=None)
    ap.add_argument("--lambda-scale", type=float, default=1.0)
    ap.add_argument("--families", default=None)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--val-protocol", default="mixed_seen_val")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--allow-duplicate", action="store_true")
    args = ap.parse_args()

    if tc.IS_STUB and os.environ.get("DIRKD_ALLOW_STUB") != "1":
        print("BLOCKED: DIRKD_TCORRUPT=stub", file=sys.stderr)
        return 4
    exp_dir = Path(args.exp_dir).resolve()
    arm = get_arm(args.arm)
    name = args.name or f"{arm.id}_{args.student}_s{args.seed}_e{args.epochs}"
    run = exp_dir / "runs" / name
    done = run / "DONE"
    last = run / "weights" / "last.pt"
    if done.exists():
        print(f"[train_arm] {name}: DONE exists")
        return 0
    if last.exists():
        import torch
        try:
            ck = torch.load(last, map_location="cpu", weights_only=False)
        except Exception as exc:
            print(f"BLOCKED: cannot load {last}: {exc}", file=sys.stderr)
            return 4
        if int(ck.get("epoch", -1)) < 0:
            done.write_text("completed-checkpoint\n")
            return 0

    data = Path(args.data) if args.data else dpaths.data_yaml("dv_ir")
    families = (tuple(f.strip() for f in args.families.split(",") if f.strip())
                if args.families else None)
    teacher = None
    if arm.teacher is not None:
        teacher = (Path(args.teacher_ckpt) if args.teacher_ckpt
                   else ts.teacher_for(arm.teacher_role, args.seed, None))
        if not teacher.exists():
            print(f"BLOCKED: teacher {teacher}", file=sys.stderr)
            return 4
    sig = (arm.id, args.student, args.seed, args.epochs, args.close_mosaic,
           tuple(families) if families else tuple(tc.SEEN),
           ts.sha256(teacher) if teacher else None)
    dup = _dup(exp_dir, name, sig)
    if dup is not None and not args.allow_duplicate:
        print(f"BLOCKED: duplicate run {dup}", file=sys.stderr)
        return 4
    run.mkdir(parents=True, exist_ok=True)
    code = ts.code_state()
    (run / "code_state.json").write_text(json.dumps(code, indent=1) + "\n")
    (exp_dir / "logs").mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "logs" / "run_ledger.jsonl", "a") as f:
        f.write(json.dumps({"event": "start", "name": name,
                            "signature": list(sig), "git_sha": ts.git_sha(),
                            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")

    trainer_kind = trainer_for(arm.id)
    lrf = ts.prefix_lrf(args.epochs)
    from ultralytics import YOLO

    if trainer_kind == "dirkd":
        from dirkd.trainer import DegradedKDTrainer

        class RunTrainer(DegradedKDTrainer):
            arm_id = arm.id
            views = arm.views
            corrupt = arm.corrupt
            teacher_kind = "clean_ir" if arm.teacher else None
            teacher_ckpt = (str(args.teacher_ckpt) if args.teacher_ckpt
                            else str(dpaths.ref_e00()))
            ref_ckpt = str(dpaths.ref_e00())
            probe_path = str(args.probe_path) if args.probe_path else None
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
            rgb_yaml = str(dpaths.data_yaml("dv_rgb"))
    else:
        try:
            from privkd.trainer import PrivKDTrainer  # Phase 3
        except Exception as exc:
            print(f"BLOCKED: priv trainer not built yet ({exc})", file=sys.stderr)
            return 4

        from privkd.arms import PRIV_CFG
        _cfg = PRIV_CFG.get(arm.id, {})
        _fused = args.fused_ckpt
        if _fused is None and _cfg.get("fused_role") == "e30deg":
            _fused = str(EXP / "runs" / "teachers" / "e30deg_s0_e40" / "weights" / "best.pt")
        elif _fused is None and _cfg.get("fused_role") == "e10deg":
            _fused = str(EXP / "runs" / "teachers" / "e10deg_s0_e40" / "weights" / "best.pt")
        elif _fused is None and _cfg.get("fused_role") == "e30":
            _fused = str(REPO / "experiments/12_degraded_ir_distill/refs/e30_v2_100ep/weights/best.pt")

        class RunTrainer(PrivKDTrainer):
            arm_id = arm.id
            run_seed = args.seed
            student_name = args.student
            train_families = families
            p_clean = 0.5
            val_protocol = args.val_protocol
            view_names = _cfg.get("view_names", ("deg", "clean"))
            views = "ccr" if "rgb" in _cfg.get("view_names", ("deg", "clean")) else "cc"
            rgb_yaml = str(dpaths.data_yaml("dv_rgb"))
            e00_input = _cfg.get("e00_input", "clean")
            teacher_ir_input = _cfg.get("teacher_ir_input")
            proxy_kind = _cfg.get("proxy_kind")
            fused_ckpt = _fused
            probe_path = str(args.probe_path) if args.probe_path else None
            lambda_scale = args.lambda_scale
            teacher_kind = "clean_ir" if arm.teacher else None
            teacher_ckpt = (str(args.teacher_ckpt) if args.teacher_ckpt
                            else str(dpaths.ref_e00()))
            lambda_feat = arm.lambda_feat
            lambda_score = arm.lambda_score
            lambda_box = arm.lambda_box
            feat_levels = arm.feat_levels

    student = ts.student_ckpt(args.student)
    resume = last.exists()
    model = YOLO(str(last) if resume else str(student))
    kw = dict(trainer=RunTrainer, data=str(data), epochs=args.epochs,
              patience=args.epochs, batch=args.batch, imgsz=args.imgsz,
              seed=args.seed, workers=args.workers, deterministic=True,
              project=str(exp_dir / "runs"), name=name, exist_ok=True, val=True,
              save=True, cache=False, plots=False, close_mosaic=args.close_mosaic,
              optimizer="MuSGD", lr0=0.01, lrf=lrf, momentum=0.937,
              weight_decay=5e-4, warmup_epochs=ts.E00_WARMUP, warmup_momentum=0.8,
              warmup_bias_lr=0.1, augmentations=[], fraction=args.fraction)
    if args.device:
        kw["device"] = args.device
    if resume:
        kw["resume"] = True
    t0 = time.time()
    print(f"[train_arm] {'RESUME' if resume else 'START'} {name} arm={arm.id} "
          f"trainer={trainer_kind} seeds/epochs={args.seed}/{args.epochs}", flush=True)
    model.train(**kw)
    wall = time.time() - t0
    best_val = None
    csvp = run / "results.csv"
    if csvp.exists():
        import csv
        rows = list(csv.DictReader(csvp.open()))
        if rows:
            best_val = max(float(x["metrics/mAP50-95(B)"]) for x in rows)
    _kd_med = _kd_medians(run)
    meta = {"name": name, "kd_over_det_median": _kd_med.get("kd_over_det"), "kd_part_medians": _kd_med, "arm": arm.as_dict(), "seed": args.seed,
            "student": args.student, "epochs": args.epochs, "batch": args.batch,
            "imgsz": args.imgsz, "optimizer": "MuSGD", "lr0": 0.01, "lrf": lrf,
            "close_mosaic": args.close_mosaic, "val_protocol": args.val_protocol,
            "families": list(families) if families else list(tc.SEEN),
            "params_sha": tc.PARAMS_SHA, "tcorrupt": tc.describe(),
            "git_sha": ts.git_sha(), "trainer": trainer_kind,
            "fused_ckpt": args.fused_ckpt, "signature": list(sig),
            "best_val_mAP50_95": best_val, "wall_h": round(wall / 3600, 3),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (run / "ref_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    if (arm.teacher is not None or args.fused_ckpt) and not _kd_med.get("kd_over_det"):
        print(f"[train_arm] BLOCKED: KD arm finished without kd_log.csv/kd_over_det "
              f"({run}/kd_log.csv) - refusing DONE (possible silent no-KD run)", file=sys.stderr)
        return 4
    dc = _deploy_check(run)
    if not dc["stock"]:
        print(f"[train_arm] DEPLOY CHECK FAILED: {dc}", file=sys.stderr)
        return 1
    done.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    with open(exp_dir / "logs" / "run_ledger.jsonl", "a") as f:
        f.write(json.dumps({"event": "done", "name": name, "git_sha": ts.git_sha(),
                            "wall_h": round(wall / 3600, 3),
                            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    print(f"[train_arm] DONE {name} in {wall/3600:.2f} h; best val {best_val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
