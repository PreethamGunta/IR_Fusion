"""Pilot E1 (CPU): IR vs RGB label-stream disagreement on the train split.

DroneVehicle annotates the same frames twice (``*labelr`` for IR, ``*label`` for
RGB).  If the two streams disagree on the *same matched box* for
van/freight_car/truck, the label-noise ceiling has to be discussed; below 3%
the topic is dropped.  Matching is greedy by IoU >= 0.5 within one image.

    python -m dirkd.label_streams --root $DV_ROOT --split train \
        --out results/pilot_E1_label_streams.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("car", "truck", "bus", "van", "freight_car")
WATCH = (1, 3, 4)  # truck, van, freight_car
IOU_MATCH = 0.5


def read_labels(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 5), dtype=np.float64)
    rows = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            rows.append([float(v) for v in p[:5]])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def xywhn_to_xyxy(b: np.ndarray, w: int, h: int) -> np.ndarray:
    out = np.empty_like(b)
    out[:, 0] = (b[:, 1] - b[:, 3] / 2) * w
    out[:, 1] = (b[:, 2] - b[:, 4] / 2) * h
    out[:, 2] = (b[:, 1] + b[:, 3] / 2) * w
    out[:, 3] = (b[:, 2] + b[:, 4] / 2) * h
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb - inter > 0 else 0.0


def match(image_ir: np.ndarray, image_rgb: np.ndarray) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matches by descending IoU."""
    if not len(image_ir) or not len(image_rgb):
        return []
    pairs = []
    for i, a in enumerate(image_ir):
        for j, b in enumerate(image_rgb):
            v = iou(a[:4], b[:4])
            if v >= IOU_MATCH:
                pairs.append((i, j, v))
    pairs.sort(key=lambda t: -t[2])
    used_i, used_j, out = set(), set(), []
    for i, j, v in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        out.append((i, j, v))
    return out


def run(root: Path, split: str) -> dict:
    ir_lab = root / "ir" / "labels" / split
    rgb_lab = root / "rgb" / "labels" / split
    stems = sorted(p.stem for p in ir_lab.glob("*.txt"))
    n_ir = n_rgb = n_match = n_class_disagree = 0
    per_class = {c: {"matched": 0, "disagree": 0} for c in CLASSES}
    watch_m = watch_d = 0
    for stem in stems:
        a = read_labels(ir_lab / f"{stem}.txt")
        b = read_labels(rgb_lab / f"{stem}.txt")
        n_ir += len(a)
        n_rgb += len(b)
        with Image.open(root / "ir" / "images" / split / f"{stem}.jpg") as im:
            w, h = im.size
        ax = xywhn_to_xyxy(a, w, h) if len(a) else np.zeros((0, 4))
        bx = xywhn_to_xyxy(b, w, h) if len(b) else np.zeros((0, 4))
        for i, j, _v in match(ax, bx):
            n_match += 1
            ci, cj = int(a[i, 0]), int(b[j, 0])
            per_class[CLASSES[ci]]["matched"] += 1
            if ci != cj:
                n_class_disagree += 1
                per_class[CLASSES[ci]]["disagree"] += 1
            if ci in WATCH or cj in WATCH:
                watch_m += 1
                watch_d += int(ci != cj)
    rate = n_class_disagree / n_match if n_match else float("nan")
    watch_rate = watch_d / watch_m if watch_m else float("nan")
    if watch_rate == watch_rate and watch_rate >= 0.08:
        decision = "discuss_label_noise_ceiling"
    elif watch_rate == watch_rate and watch_rate < 0.03:
        decision = "drop_topic"
    else:
        decision = "inconclusive"
    return {
        "split": split, "images": len(stems),
        "ir_boxes": n_ir, "rgb_boxes": n_rgb, "matched": n_match,
        "class_disagreement": n_class_disagree, "rate": rate,
        "watch_classes": [CLASSES[c] for c in WATCH],
        "watch_matched": watch_m, "watch_disagreement": watch_d,
        "watch_rate": watch_rate, "per_class": per_class,
        "decision": decision,
        "thresholds": {"discuss": 0.08, "drop": 0.03},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="results/pilot_E1_label_streams.json")
    args = ap.parse_args()
    out = run(Path(args.root), args.split)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[E1] matched={out['matched']} rate={out['rate']:.3%} "
          f"watch_rate={out['watch_rate']:.3%} -> {out['decision']}")


if __name__ == "__main__":
    main()
