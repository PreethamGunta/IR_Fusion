#!/usr/bin/env python3
"""Characterise the DroneVehicle thermal tree (CPU).

Measures the native quantities every synthetic severity is expressed against:
JPEG quality, histogram occupancy/clipping, noise floor, stripe std and
box-vs-ring contrast by luminance day/night.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
sys.path.insert(0, str(EXP / "src"))

cv2.setNumThreads(1)


def estimate_jpeg_quality(gray: np.ndarray) -> int:
    """Quality whose re-encode is closest to the decoded file."""
    best_q, best_err = 50, float("inf")
    for q in range(20, 96, 5):
        ok, buf = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            continue
        dec = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        err = float(np.mean((dec.astype(np.float32) - gray.astype(np.float32)) ** 2))
        if err < best_err:
            best_q, best_err = q, err
    return int(best_q)


def noise_floor(gray: np.ndarray, patch: int = 5) -> float:
    """Median residual std in flat 5x5 patches (vectorised)."""
    f = gray.astype(np.float32)
    h, w = f.shape
    hp, wp = h // patch, w // patch
    if hp == 0 or wp == 0:
        return float("nan")
    blocks = (f[:hp * patch, :wp * patch]
              .reshape(hp, patch, wp, patch).transpose(0, 2, 1, 3)
              .reshape(-1, patch * patch))
    res = blocks - blocks.mean(1, keepdims=True)
    std = res.std(1)
    flat = np.abs(res).mean(1) < 4.0
    return float(np.median(std[flat])) if flat.any() else float("nan")


def stripe_std(gray: np.ndarray) -> tuple[float, float]:
    f = gray.astype(np.float32)
    col = float(np.std(f.mean(axis=0) - f.mean()))
    row = float(np.std(f.mean(axis=1) - f.mean()))
    return col, row


def box_ring_contrast(gray: np.ndarray, label_path: Path, h: int, w: int):
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = (float(v) for v in parts[:5])
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        body = gray[y1:y2, x1:x2].astype(np.float32).mean()
        pad = max(4, int(0.4 * min(x2 - x1, y2 - y1)))
        ry1, ry2 = max(0, y1 - pad), min(h, y2 + pad)
        rx1, rx2 = max(0, x1 - pad), min(w, x2 + pad)
        ring = gray[ry1:ry2, rx1:rx2].astype(np.float32)
        mask = np.ones(ring.shape, bool)
        mask[(y1 - ry1):(y2 - ry1), (x1 - rx1):(x2 - rx1)] = False
        if mask.sum() < 10:
            continue
        out.append(float(abs(body - ring[mask].mean())))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=str(EXP09 / "data" / "dronevehicle_v2" / "yolo"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", default=str(EXP / "results" / "characterise_dv.json"))
    args = ap.parse_args()

    root = Path(args.dataset_root)
    imgs = sorted((root / "ir" / "images" / args.split).glob("*.jpg"))[:args.limit]
    rgb = sorted((root / "rgb" / "images" / args.split).glob("*.jpg"))[:args.limit]
    labels = root / "ir" / "labels" / args.split
    rec = {"split": args.split, "n": len(imgs), "jpeg_quality": [],
           "occupancy": [], "clip_lo": [], "clip_hi": [],
           "noise_floor": [], "col_stripe": [], "row_stripe": [],
           "contrast_day": [], "contrast_night": []}
    for i, p in enumerate(imgs):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        rec["jpeg_quality"].append(estimate_jpeg_quality(g))
        hist = np.bincount(g.ravel(), minlength=256)
        rec["occupancy"].append(int((hist > 0).sum()))
        rec["clip_lo"].append(float(hist[0] / g.size))
        rec["clip_hi"].append(float(hist[255] / g.size))
        rec["noise_floor"].append(noise_floor(g))
        c, r = stripe_std(g)
        rec["col_stripe"].append(c)
        rec["row_stripe"].append(r)
        lum = float(cv2.imread(str(rgb[i]), cv2.IMREAD_GRAYSCALE).mean()) \
            if i < len(rgb) else float(g.mean())
        key = "contrast_day" if lum >= 77.5 else "contrast_night"
        rec[key].extend(box_ring_contrast(g, labels / f"{p.stem}.txt", h, w))

    summary = {}
    for k, v in rec.items():
        if isinstance(v, list) and v:
            summary[k] = {"median": float(np.nanmedian(v)),
                          "p10": float(np.nanpercentile(v, 10)),
                          "p90": float(np.nanpercentile(v, 90)),
                          "n": len(v)}
        else:
            summary[k] = v
    summary["source"] = str(root)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
