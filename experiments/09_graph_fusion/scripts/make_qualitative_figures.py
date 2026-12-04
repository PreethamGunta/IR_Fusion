#!/usr/bin/env python3
"""Qualitative evidence for WG-Fusion (E30) on DroneVehicle val.

For 4 day + 4 night frames, saves a side-by-side PNG with:

  1. IR + ground truth
  2. RGB
  3. cross-modal attention mass at P3 (sum of alpha over RGB-window edges)
  4. mean |delta| at P3 (the correction the graph writes into the IR stream)
  5. IR + GT vs E00 vs E30 detections

The attention/delta maps come from one forward per image with
``collect_attn = True`` on the three fuse modules; the IR-only boxes are read
from the existing `results/preds/e00_ir_val.json` export, so no extra model is
loaded.

    python scripts/make_qualitative_figures.py --device 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(EXP / "src"))

GT = EXP / "results/gt/dv_v2_ir_val.json"
E00_PREDS = EXP / "results/preds/e00_ir_val.json"
E30_WEIGHTS = EXP / "runs/e30_v2_100ep/weights/best.pt"
IR_DIR = EXP / "data/dronevehicle_v2/yolo/ir/images/val"
RGB_DIR = EXP / "data/dronevehicle_v2/yolo/rgb/images/val"
OUTDIR = EXP / "paper/figures/qualitative"

NAMES = ["car", "truck", "bus", "van", "freight"]
GT_COLOR = "#2ca02c"
E00_COLOR = "#7f7f7f"
E30_COLOR = "#0072B2"


def luminance(p: Path) -> float:
    return float(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).mean())


def pick(gt_by_id: dict, ids: list[int], n: int) -> list[int]:
    """Deterministic, readable panels: prefer 8-40 GT boxes, target ~18."""
    dense = [i for i in ids if 8 <= len(gt_by_id.get(i, [])) <= 40]
    pool = dense or ids
    ranked = sorted(pool, key=lambda i: (abs(len(gt_by_id.get(i, [])) - 18), i))
    return ranked[:n]


def crop_pad(m: np.ndarray, pad_px: int, stride: int, hw) -> np.ndarray:
    """Crop the letterbox padding from a P-level map -> original frame size."""
    r = pad_px // stride
    if r:
        m = m[r:-r, :] if r * 2 < m.shape[0] else m
    return m


def draw_boxes(ax, boxes, color, ls="-", lw=1.0, alpha=1.0):
    for x, y, w, h in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec=color,
                                   ls=ls, lw=lw, alpha=alpha))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-day", type=int, default=4)
    ap.add_argument("--n-night", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--smoke", action="store_true",
                    help="1 day + 1 night, CPU")
    args = ap.parse_args()

    from ultralytics import YOLO
    from eval.geometry import unletterbox
    from gfyolo.dv_coco import split_images
    from gfyolo.paired_dataset import make_paired_dataset

    if args.smoke:
        args.n_day = args.n_night = 1
        args.device = "cpu"

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gt = json.loads(GT.read_text())
    gt_by_id: dict[int, list] = {}
    for a in gt["annotations"]:
        gt_by_id.setdefault(a["image_id"], []).append(a["bbox"])
    e00_by_id: dict[int, list] = {}
    for p in json.loads(E00_PREDS.read_text()):
        if p["score"] >= 0.3:
            x, y, w, h = p["bbox"]
            e00_by_id.setdefault(p["image_id"], []).append((x, y, w, h))

    ir_imgs = split_images("ir", "val")
    rgb_imgs = split_images("rgb", "val")
    ids = {p.name: i for i, p in enumerate(ir_imgs)}
    oracle = json.loads((EXP / "results/oracle_dv_val.json").read_text())
    thr = float(oracle["thresholds"]["day_night_luminance_thr"])
    lums = {ids[p.name]: luminance(p) for p in rgb_imgs}
    day = [i for i, l in lums.items() if l >= thr]
    night = [i for i, l in lums.items() if l < thr]
    chosen = ([("day", i) for i in pick(gt_by_id, day, args.n_day)] +
              [("night", i) for i in pick(gt_by_id, night, args.n_night)])

    ds = make_paired_dataset(str(EXP / "configs/dronevehicle_v2_paired.yaml"),
                             str(EXP / "configs/dronevehicle_v2_rgb.yaml"),
                             "val", mode="val", imgsz=640, batch=1)
    order = {Path(ds[i]["im_file"]).name: i for i in range(len(ds))}

    yolo = YOLO(str(E30_WEIGHTS))
    mdl = yolo.model
    fuses = [m for m in mdl.model if getattr(m, "is_fuse", False)]
    for m in fuses:
        m.collect_attn = True

    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7,
                         "axes.labelsize": 7})

    for phase, iid in chosen:
        name = ir_imgs[iid].name
        b = ds[order[name]]
        x = b["img"][None]
        with torch.no_grad():
            res = yolo.predict(x, imgsz=640, conf=args.conf, iou=0.6,
                               max_det=100, device=args.device, verbose=False)[0]

        f3 = fuses[0]  # P3
        delta = f3.last_delta
        if delta is None:
            raise RuntimeError("E30 did not store last_delta")
        dmag = delta.abs().mean(1)[0].float().cpu().numpy()
        dmag = crop_pad(dmag, 64, 8, dmag.shape)

        amap = None
        if f3.last_attn is not None:
            w = f3.last_attn["weights"][0].float().cpu().numpy()   # [N,K]
            cross = f3.last_attn["is_cross"][0].cpu().numpy()      # [N,K]
            mass = (w * cross).sum(1) / np.clip(w.sum(1), 1e-9, None)
            amap = crop_pad(mass.reshape(80, 80), 64, 8, dmag.shape)

        ir = cv2.cvtColor(cv2.imread(str(IR_DIR / name)), cv2.COLOR_BGR2RGB)
        rgb = cv2.cvtColor(cv2.imread(str(RGB_DIR / name)), cv2.COLOR_BGR2RGB)
        h0, w0 = ir.shape[:2]

        boxes = res.boxes
        e30 = []
        if boxes is not None and len(boxes):
            bb = unletterbox(boxes.xyxy.clone(), h0, w0, imgsz=640).cpu().numpy()
            for (x1, y1, x2, y2), s in zip(bb, boxes.conf.cpu().numpy()):
                if s >= 0.3:
                    e30.append((x1, y1, x2 - x1, y2 - y1))

        fig, axs = plt.subplots(1, 5, figsize=(15.5, 3.3))
        axs[0].imshow(ir)
        draw_boxes(axs[0], gt_by_id.get(iid, []), GT_COLOR, lw=0.9)
        axs[0].set_title(f"IR + GT ({len(gt_by_id.get(iid, []))} boxes)")

        axs[1].imshow(rgb)
        axs[1].set_title("RGB")

        if amap is not None:
            im = axs[2].imshow(amap, cmap="magma", vmin=0, vmax=max(0.35, amap.max()))
            fig.colorbar(im, ax=axs[2], fraction=0.046, pad=0.02)
        axs[2].set_title("cross-modal attention mass (P3)")

        im = axs[3].imshow(dmag, cmap="viridis")
        fig.colorbar(im, ax=axs[3], fraction=0.046, pad=0.02)
        axs[3].set_title(r"mean $|\Delta|$ (P3)")

        axs[4].imshow(ir)
        draw_boxes(axs[4], gt_by_id.get(iid, []), GT_COLOR, lw=0.7, alpha=0.8)
        draw_boxes(axs[4], e00_by_id.get(iid, []), E00_COLOR, ls="--", lw=0.9)
        draw_boxes(axs[4], e30, E30_COLOR, lw=1.1)
        axs[4].set_title("GT (green) | E00 (grey) | E30 (blue)")

        for a in axs:
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"{phase.upper()}  {name}   (lum {lums[iid]:.1f})",
                     y=1.00, fontsize=8)
        fig.tight_layout()
        out = outdir / f"{phase}_{name.replace('.jpg', '')}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[qual] {out}  gt={len(gt_by_id.get(iid, []))} "
              f"e00={len(e00_by_id.get(iid, []))} e30={len(e30)}", flush=True)

    print(f"[qual] wrote {len(chosen)} panels to {outdir}")


if __name__ == "__main__":
    main()
