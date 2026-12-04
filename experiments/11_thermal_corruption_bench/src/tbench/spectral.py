#!/usr/bin/env python3
"""Fourier sensitivity of a detector: AP vs added sinusoid frequency.

Yin et al. (2019) style heat map on the validation split.  Inference only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
for p in (str(EXP / "src"), str(EXP09 / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval.coco_eval import evaluate  # noqa: E402


def _perturb(g: np.ndarray, fx: float, fy: float, amp: float) -> np.ndarray:
    h, w = g.shape
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    wave = np.sin(2.0 * np.pi * (fx * u + fy * v))
    return np.clip(g.astype(np.float32) + amp * wave, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--gt", default=str(EXP09 / "results" / "gt" / "dv_v2_ir_val.json"))
    ap.add_argument("--dataset-root", default=str(EXP09 / "data" / "dronevehicle_v2" / "yolo"))
    ap.add_argument("--freqs", default="2,4,8,16,32,64")
    ap.add_argument("--angles", default="0,45,90,135")
    ap.add_argument("--amp", type=float, default=24.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    root = Path(args.dataset_root)
    imgs = sorted((root / "ir" / "images" / args.split).glob("*.jpg"))
    if args.limit:
        imgs = imgs[:args.limit]
    gt = json.loads(Path(args.gt).read_text())
    if args.limit:
        ids = set(range(len(imgs)))
        gt = {"images": [i for i in gt["images"] if i["id"] in ids],
              "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
              "categories": gt["categories"]}
    model = YOLO(args.weights)
    out_dir = EXP / "results" / "preds" / "spectral" / Path(args.weights).parent.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)

    def run(name: str, fx: float, fy: float) -> dict:
        preds = []
        for c0 in range(0, len(imgs), args.batch):
            arrs = []
            for p in imgs[c0:c0 + args.batch]:
                g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                arrs.append(_perturb(g, fx, fy, args.amp))
            t = torch.from_numpy(np.stack(arrs))[:, None].repeat(1, 3, 1, 1)
            res = model.predict(t, imgsz=640, conf=0.001, iou=0.6, max_det=100,
                                device=args.device, verbose=False)
            for off, r in enumerate(res):
                b = r.boxes
                if b is None or len(b) == 0:
                    continue
                xy = b.xyxy.cpu().tolist()
                for j in range(len(b)):
                    x1, y1, x2, y2 = xy[j]
                    preds.append({"image_id": c0 + off,
                                  "category_id": int(b.cls[j].item()) + 1,
                                  "bbox": [round(x1, 2), round(y1, 2),
                                           round(x2 - x1, 2), round(y2 - y1, 2)],
                                  "score": round(float(b.conf[j].item()), 6)})
        (out_dir / f"{name}.json").write_text(json.dumps(preds))
        rec = evaluate(gt, preds, conf=0.001, max_det=100)
        print(f"[spectral] {name:16s} AP {rec['AP']:.4f}", flush=True)
        return {"AP": rec["AP"], "AP50": rec["AP50"]}

    freqs = [float(x) for x in args.freqs.split(",")]
    angles = [float(x) for x in args.angles.split(",")]
    clean = None
    cells = {}
    for ang in angles:
        for f in freqs:
            rad = np.deg2rad(ang)
            fx, fy = f * np.cos(rad), f * np.sin(rad)
            name = f"f{f:g}_a{ang:g}"
            cells[name] = {"freq": f, "angle": ang, **run(name, fx, fy)}
    clean = run("clean", 0.0, 0.0)
    out = {"weights": args.weights, "amp": args.amp, "clean": clean,
           "cells": cells, "n_images": len(imgs)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[spectral] wrote {args.out}")


if __name__ == "__main__":
    main()
