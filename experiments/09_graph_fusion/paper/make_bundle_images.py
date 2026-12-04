#!/usr/bin/env python3
"""Create bundle images: raw/boxed examples and RGB degradation gallery.

CPU-only, read-only on the dataset; no model inference (uses exported test
predictions). Output layout:

    <out>/bbox_examples/<split>_<id>_{ir_raw,rgb_raw,ir_gt,rgb_gt,
                                   ir_e00,ir_e10,ir_e30,ir_all}.png
    <out>/raw/<split>_<id>_{ir,rgb}.jpg
    <out>/degradation_examples/<split>_<id>_degradation.png
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
YOLO = EXP / "data/dronevehicle_v2/yolo"
GT_TEST = EXP / "results/gt/dv_v2_ir_test.json"
GT_VAL = EXP / "results/gt/dv_v2_ir_val.json"
PRED = {
    "e00": EXP / "results/preds/e00_ir_test.json",
    "e10": EXP / "results/preds/e10_v2_100ep_test.json",
    "e30": EXP / "results/preds/e30_v2_100ep_test.json",
}
COLORS = {  # BGR
    "gt": (0, 170, 0),
    "e00": (150, 150, 150),
    "e10": (0, 150, 255),
    "e30": (220, 90, 0),
}


def load_gt(path):
    d = json.loads(path.read_text())
    by_id = {}
    for a in d["annotations"]:
        by_id.setdefault(a["image_id"], []).append(a["bbox"])
    return d["images"], by_id


def load_preds(path, conf=0.3):
    by_id = {}
    for p in json.loads(path.read_text()):
        if p["score"] >= conf:
            by_id.setdefault(p["image_id"], []).append(p["bbox"])
    return by_id


def draw(img, boxes, colour, lw=1, dashed=False):
    out = img.copy()
    for x, y, w, h in boxes:
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        if dashed:
            for xx in range(x1, x2, 8):
                cv2.line(out, (xx, y1), (min(xx + 4, x2), y1), colour, lw)
                cv2.line(out, (xx, y2), (min(xx + 4, x2), y2), colour, lw)
            for yy in range(y1, y2, 8):
                cv2.line(out, (x1, yy), (x1, min(yy + 4, y2)), colour, lw)
                cv2.line(out, (x2, yy), (x2, min(yy + 4, y2)), colour, lw)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, lw)
    return out


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (520, 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def luminance(p):
    return float(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).mean())


def pick_frames(split, n_day=2, n_night=2, lo=5, hi=30):
    imgs, gt = load_gt(GT_TEST if split == "test" else GT_VAL)
    day, night = [], []
    for im in imgs:
        if not (lo <= len(gt.get(im["id"], [])) <= hi):
            continue
        p = YOLO / "rgb/images" / split / im["file_name"]
        if not p.exists():
            continue
        lum = luminance(p)
        (day if lum >= 77.5 else night).append(im)
        if len(day) >= n_day and len(night) >= n_night:
            break
    return day[:n_day], night[:n_night]


def bbox_gallery(out: Path, split="test"):
    imgs, gt = load_gt(GT_TEST if split == "test" else GT_VAL)
    by_name = {im["file_name"]: im for im in imgs}
    preds = {k: load_preds(v) for k, v in PRED.items()}
    day, night = pick_frames(split)
    out.mkdir(parents=True, exist_ok=True)
    for phase, group in (("day", day), ("night", night)):
        for im in group:
            iid, name = im["id"], im["file_name"]
            ir = cv2.imread(str(YOLO / "ir/images" / split / name))
            rgb = cv2.imread(str(YOLO / "rgb/images" / split / name))
            stem = f"{split}_{iid:05d}_{phase}"
            cv2.imwrite(str(out / f"{stem}_ir_raw.png"), ir)
            cv2.imwrite(str(out / f"{stem}_rgb_raw.png"), rgb)
            cv2.imwrite(str(out / f"{stem}_ir_gt.png"),
                        label(draw(ir, gt.get(iid, []), COLORS["gt"]), "IR + GT"))
            cv2.imwrite(str(out / f"{stem}_rgb_gt.png"),
                        label(draw(rgb, gt.get(iid, []), COLORS["gt"]), "RGB + GT"))
            for k in ("e00", "e10", "e30"):
                cv2.imwrite(
                    str(out / f"{stem}_ir_{k}.png"),
                    label(draw(ir, preds[k].get(iid, []), COLORS[k]),
                          f"IR + {k.upper()} (conf>=0.3)"),
                )
            allb = draw(ir, gt.get(iid, []), COLORS["gt"], lw=1)
            allb = draw(allb, preds["e00"].get(iid, []), COLORS["e00"], lw=1, dashed=True)
            allb = draw(allb, preds["e10"].get(iid, []), COLORS["e10"], lw=1)
            allb = draw(allb, preds["e30"].get(iid, []), COLORS["e30"], lw=2)
            cv2.imwrite(str(out / f"{stem}_ir_all.png"),
                        label(allb, "GT green | E00 grey | E10 orange | E30 blue"))
            print(f"[img] {stem} gt={len(gt.get(iid, []))} "
                  f"e00={len(preds['e00'].get(iid, []))} "
                  f"e10={len(preds['e10'].get(iid, []))} "
                  f"e30={len(preds['e30'].get(iid, []))}", flush=True)


def perturb(rgb, cond):
    if cond == "clean":
        return rgb
    if cond == "blackout":
        return np.zeros_like(rgb)
    if cond == "blur3":
        return cv2.GaussianBlur(rgb, (0, 0), 3.0)
    if cond == "shift6":
        h, w = rgb.shape[:2]
        m = np.float32([[1, 0, 6], [0, 1, 6]])
        return cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    raise ValueError(cond)


def degradations(out: Path, split="val"):
    imgs, gt = load_gt(GT_VAL)
    day, night = pick_frames(split)
    out.mkdir(parents=True, exist_ok=True)
    for phase, group in (("day", day), ("night", night)):
        for im in group:
            iid, name = im["id"], im["file_name"]
            ir = cv2.imread(str(YOLO / "ir/images" / split / name))
            rgb = cv2.imread(str(YOLO / "rgb/images" / split / name))
            rows = []
            for cond in ("clean", "blackout", "blur3", "shift6"):
                r = perturb(rgb, cond)
                left = label(ir.copy(), "IR (unchanged)")
                right = label(r, f"RGB {cond}")
                rows.append(cv2.hconcat([left, right]))
            grid = cv2.vconcat(rows)
            stem = f"{split}_{iid:05d}_{phase}"
            cv2.imwrite(str(out / f"{stem}_degradation.png"), grid)
            print(f"[img] degradation {stem}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.out)
    bbox_gallery(root / "bbox_examples", "test")
    degradations(root / "degradation_examples", "val")
    # raw copies for the same frames
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for kind in ("ir", "rgb"):
        for p in sorted((root / "bbox_examples").glob(f"test_*_{kind}_raw.png")):
            cv2.imwrite(str(raw / p.name.replace("_raw", "")), cv2.imread(str(p)))
    print("[img] done")
