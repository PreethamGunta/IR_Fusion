#!/usr/bin/env python3
"""Profile params, GFLOPs and A100 latency for the 09 arms.

Measures the **network forward only** (`_predict_once`), so the numbers are
not contaminated by Ultralytics preprocessing or NMS. Input is 512x640 at
batch 1 (the native DroneVehicle frame); E00 is 3-channel, the fused arms are
6-channel [IR|RGB].

    python scripts/profile_models.py --out results/profiling_a100.json

Notes
- FP16 on the fused arms is the *deployed* mixed-precision path: the fuse
  modules force themselves to fp32 on the first forward (documented in
  `gfyolo/model.py`), so fp16 here means half backbone + fp32 fuse.
- GFLOPs are counted with `torch.utils.flop_counter` on the fp32 pass; custom
  einsum/elementwise ops are counted through their aten decompositions.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(EXP / "src"))

MODELS = [
    # label, project, run, channels
    ("e00_ir", "runs", "e00_ir", 3),
    ("e10_v2_100ep", "runs", "e10_v2_100ep", 6),
    ("e30_v2_100ep", "runs", "e30_v2_100ep", 6),
    ("e41_v2_80ep", "runs_g2", "e41_v2_80ep", 6),
]


def fuse_param_count(mdl) -> int:
    return sum(p.numel() for m in mdl.model
               if getattr(m, "is_fuse", False)
               for p in m.parameters())


def bench_cuda(fn, warmup: int, iters: int) -> float:
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def bench_cpu(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def profile_one(label, project, run, channels, device, warmup, iters,
                height, width):
    import torch
    from ultralytics import YOLO
    from torch.utils.flop_counter import FlopCounterMode

    weights = EXP / project / run / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"missing checkpoint: {weights}")

    yolo = YOLO(str(weights))
    mdl = yolo.model.to(device).float().eval()
    # GPU-only export flags: avoid any implicit amp/half switch in forward.
    mdl.fp16 = False
    params_total = sum(p.numel() for p in mdl.parameters())
    params_fuse = fuse_param_count(mdl)

    x32 = torch.zeros(1, channels, height, width, device=device)

    def fwd(t):
        with torch.inference_mode():
            return mdl._predict_once(t)

    # GFLOPs (fp32, one pass)
    with FlopCounterMode(display=False) as fc:
        fwd(x32)
    gflops = fc.get_total_flops() / 1e9

    lat32 = bench_cuda(lambda: fwd(x32), warmup, iters) if device.startswith("cuda") \
        else bench_cpu(lambda: fwd(x32), warmup, iters)

    # FP16 pass. The fused arms' fuse modules promote themselves to fp32.
    mdl.half()
    x16 = x32.half()
    lat16 = bench_cuda(lambda: fwd(x16), warmup, iters) \
        if device.startswith("cuda") else bench_cpu(lambda: fwd(x16), warmup, iters)
    mdl.float()

    rec = {
        "model": label, "run": f"{project}/{run}", "weights": str(weights),
        "input": [1, channels, height, width],
        "params_total": int(params_total),
        "params_total_m": round(params_total / 1e6, 3),
        "params_fuse": int(params_fuse),
        "params_fuse_m": round(params_fuse / 1e6, 3),
        "gflops_fp32": round(gflops, 2),
        "latency_fp32_ms": round(lat32, 3),
        "latency_fp16_ms": round(lat16, 3),
        "fps_fp32": round(1000.0 / lat32, 1),
        "fps_fp16": round(1000.0 / lat16, 1),
        "warmup": warmup, "iters": iters,
        "device": device,
        "note": ("fuse modules force fp32 by design; fp16 = half backbone + "
                 "fp32 fuse" if params_fuse else "single-stream, pure fp16"),
    }
    print(f"[profile] {label:18s} params {rec['params_total_m']:.2f} M "
          f"(fuse {rec['params_fuse_m']:.2f} M) | {gflops:7.2f} GFLOPs | "
          f"fp32 {lat32:6.2f} ms ({rec['fps_fp32']:6.1f} FPS) | "
          f"fp16 {lat16:6.2f} ms ({rec['fps_fp16']:6.1f} FPS)", flush=True)
    del mdl, yolo, x32, x16
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/profiling_a100.json")
    ap.add_argument("--device", default="0",
                    help="cuda index, or 'cpu' for a smoke test")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--smoke", action="store_true",
                    help="1 warmup / 2 iters, CPU unless --device given")
    ap.add_argument("--models", default="",
                    help="comma list of labels (default: all)")
    args = ap.parse_args()

    device = args.device
    if device.isdigit():
        device = f"cuda:{device}"
    if args.smoke:
        args.warmup, args.iters = 1, 2
        if device.startswith("cuda"):
            device = "cpu"

    wanted = {m.strip() for m in args.models.split(",") if m.strip()}
    rows = [profile_one(label, proj, run, ch, device,
                        args.warmup, args.iters, args.height, args.width)
            for label, proj, run, ch in MODELS
            if not wanted or label in wanted]

    out = Path(args.out)
    if not out.is_absolute():
        out = EXP / out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": device,
        "input_hw": [args.height, args.width],
        "batch": 1,
        "warmup": args.warmup, "iters": args.iters,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": rows,
    }
    out.write_text(json.dumps(payload, indent=1))
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0]
                                          if k not in ("note",)])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"[profile] wrote {out} and {csv_path}")


if __name__ == "__main__":
    main()
