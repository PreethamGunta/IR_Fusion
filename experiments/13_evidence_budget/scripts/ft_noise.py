#!/usr/bin/env python3
"""X17 whitening fine-tune launcher (H2 second half)."""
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
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(REPO / "experiments" / "12_degraded_ir_distill" / "src"))
sys.path.insert(0, str(REPO / "experiments" / "14_evidence_gated_labels" / "src"))

from ebudget.noise_trainer import NoiseTrainer  # noqa: E402
from dirkd import tcorrupt_shim as tc  # noqa: E402
from elabels import upstream  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["CS", "W", "0", "RS"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--sigma-json", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default=str(EXP / "runs"))
    args = ap.parse_args()

    upstream.check_pins(strict=True)
    if tc.IS_STUB and os.environ.get("DIRKD_ALLOW_STUB") != "1":
        print("BLOCKED: DIRKD_TCORRUPT=stub", file=sys.stderr)
        raise SystemExit(4)

    run = Path(args.project) / args.name
    done = run / "DONE"
    if done.exists():
        print(f"[ft_noise] {args.name}: DONE exists")
        return 0
    sig = json.loads(Path(args.sigma_json).read_text())
    fam = sig.get("families", {}).get("CS", {})
    if args.arm == "CS" and fam.get("status") == "dropped":
        run.mkdir(parents=True, exist_ok=True)
        done.write_text("SKIPPED\n")
        print(f"[ft_noise] {args.name}: CS dropped; SKIPPED")
        return 0
    sigma_star = float(fam.get("sigma_star", 8.0))

    from ultralytics import YOLO
    model = YOLO(args.init)
    kind = "CS" if args.arm == "CS" else ("W" if args.arm == "W" else "RS")

    class Run(NoiseTrainer):
        run_seed = args.seed
        noise_kind = "none" if args.arm == "0" else kind
        sigma_star = sigma_star
        p_noise = 0.5
        val_protocol = "clean"

    run.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model.train(trainer=Run, data=args.data, epochs=args.epochs,
                patience=args.epochs, batch=16, imgsz=640, seed=args.seed,
                workers=8, deterministic=True, project=str(Path(args.project)),
                name=args.name, exist_ok=True, val=True, save=True, cache=False,
                plots=False, close_mosaic=10, optimizer="MuSGD", lr0=0.002,
                lrf=0.1, momentum=0.937, weight_decay=5e-4, warmup_epochs=1.0,
                warmup_momentum=0.8, warmup_bias_lr=0.1, cos_lr=True,
                mosaic=0.0, scale=0.0, fliplr=0.5, flipud=0.5, augmentations=[])
    wall = time.time() - t0
    meta = {"name": args.name, "arm": args.arm, "seed": args.seed,
            "noise_kind": Run.noise_kind, "sigma_star": sigma_star,
            "wall_h": round(wall / 3600, 3), "params_sha": tc.PARAMS_SHA,
            "stub": bool(tc.IS_STUB),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (run / "ref_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    done.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    print(f"[ft_noise] DONE {args.name} in {wall/3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
