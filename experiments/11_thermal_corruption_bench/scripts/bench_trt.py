#!/usr/bin/env python3
"""TensorRT latency benchmark, batch 1, 640x512, including NMS."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--max-det", type=int, default=100)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    model = YOLO(args.engine, task="detect")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (512, 640, 3), dtype=np.uint8)

    def one():
        return model.predict(img, imgsz=640, conf=args.conf, iou=args.iou,
                             max_det=args.max_det, device=args.device,
                             verbose=False, half=True)

    for _ in range(args.warmup):
        one()
    torch.cuda.synchronize()
    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        one()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(times)
    out = {"engine": args.engine, "gpu": torch.cuda.get_device_name(0),
           "imgsz": [512, 640], "batch": 1, "warmup": args.warmup,
           "iters": args.iters, "mean_ms": float(a.mean()),
           "p50_ms": float(np.percentile(a, 50)),
           "p99_ms": float(np.percentile(a, 99)),
           "fps": float(1000.0 / a.mean())}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
