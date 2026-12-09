#!/usr/bin/env python3
"""finetune_teacher.py — real E30-deg / E10-deg learned launcher (exp 15)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(REPO / "experiments" / "12_degraded_ir_distill" / "src"))

from privkd.teacher_ft import DegIRPairTrainer  # noqa: E402
from dirkd import tcorrupt_shim as tc  # noqa: E402


def _sha(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=["e30", "e10"], default="e30")
    ap.add_argument("--init", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--deg-ir-only", action="store_true", default=True)
    ap.add_argument("--no-deg-ir-only", dest="deg_ir_only", action="store_false")
    ap.add_argument("--rrg-lite", action="store_true")
    ap.add_argument("--convgate-lite", action="store_true")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-stub", action="store_true",
                    help="CPU smoke only (DIRKD_ALLOW_STUB=1)")
    args = ap.parse_args()

    if tc.IS_STUB and not args.allow_stub:
        print("BLOCKED: DIRKD_TCORRUPT=stub (set --allow-stub for CPU smoke)",
              file=sys.stderr)
        return 4
    init = Path(args.init)
    run = EXP / "runs" / "teachers" / args.name
    done = run / "DONE"
    last = run / "weights" / "last.pt"
    if done.exists():
        print(f"[finetune_teacher] {args.name}: DONE exists")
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
    _fuse = "E30" if args.base == "e30" else "E10"
    _fuse_kwargs = {"d": 128} if _fuse == "E30" else {}
    paired = str(EXP09 / "configs" / "dronevehicle_v2_paired.yaml")
    rgb = str(EXP09 / "configs" / "dronevehicle_v2_rgb.yaml")

    class Run(DegIRPairTrainer):
        run_seed = args.seed
        deg_ir_only = bool(args.deg_ir_only)
        fuse = _fuse
        fuse_kwargs = _fuse_kwargs
        paired_yaml = paired
        rgb_yaml = rgb

    from ultralytics import YOLO
    resume = last.exists()
    model = YOLO(str(last) if resume else str(init))
    kw = dict(trainer=Run, data=paired, epochs=args.epochs, patience=args.epochs,
              batch=16, imgsz=args.imgsz, seed=args.seed, workers=args.workers,
              deterministic=True, project=str(EXP / "runs" / "teachers"),
              name=args.name, exist_ok=True, val=True, save=True, cache=False,
              plots=False, close_mosaic=5, optimizer="MuSGD", lr0=0.002,
              lrf=0.1, momentum=0.937, weight_decay=5e-4, warmup_epochs=1.0,
              warmup_momentum=0.8, warmup_bias_lr=0.0, cos_lr=True,
              augmentations=[], fraction=args.fraction)
    if args.device:
        kw["device"] = args.device
    if resume:
        kw["resume"] = True
    run.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[finetune_teacher] {'RESUME' if resume else 'START'} {args.name} "
          f"base={args.base} deg={args.deg_ir_only}", flush=True)
    model.train(**kw)
    wall = time.time() - t0
    meta = {"name": args.name, "base": args.base, "init": str(init),
            "init_sha256": _sha(init) if init.exists() else None,
            "deg_ir_only": bool(args.deg_ir_only), "rrg_lite": args.rrg_lite,
            "convgate_lite": args.convgate_lite, "seed": args.seed,
            "epochs": args.epochs, "families": list(tc.SEEN), "p_clean": 0.5,
            "params_sha": tc.PARAMS_SHA, "tcorrupt": tc.describe(),
            "stub": bool(tc.IS_STUB), "wall_h": round(wall / 3600, 3),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (run / "ref_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    done.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print(f"[finetune_teacher] DONE {args.name} in {wall/3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
