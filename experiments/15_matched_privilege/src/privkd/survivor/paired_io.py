"""paired_io — minimal paired 6-ch pipeline for Survivor B.

Mirrors eval_paired_corrupt: IR corrupted at native resolution (eval_spec +
seed_for(PARAMS_BASE, cond, stem)), RGB clean, square-640 letterbox, same
predict postprocess family.  Deterministic sorted stems, fixed batches.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from dirkd import tcorrupt_shim as tc

EXP09 = Path(__file__).resolve().parents[4] / "experiments" / "09_graph_fusion"
GT_PATH = EXP09 / "results/gt/dv_v2_ir_val.json"


def dv_root() -> Path:
    envp = Path(__file__).resolve().parents[4] / "experiments/12_degraded_ir_distill/logs/node.env"
    if "DV_ROOT" in os.environ:
        return Path(os.environ["DV_ROOT"])
    if envp.exists():
        for line in envp.read_text().splitlines():
            if line.startswith("DV_ROOT="):
                return Path(line.split("=", 1)[1].strip())
    return EXP09 / "data/dronevehicle_v2/yolo"


def val_stems(gt=None):
    gt = gt if gt is not None else json.loads(GT_PATH.read_text())
    imgs = sorted(gt["images"], key=lambda im: im["file_name"])
    return [(im["id"], Path(im["file_name"]).stem, im["file_name"]) for im in imgs]


def _label_boxes(stem: str, h: int, w: int):
    f = dv_root() / "ir/labels/val" / f"{stem}.txt"
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        _, cx, cy, bw, bh = (float(v) for v in p[:5])
        out.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                    (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def load_pair(stem: str, fname: str, cond: str = "clean", ir_override=None):
    """Return (ir_u8 HxWx3 corrupted, rgb_u8 HxWx3 clean)."""
    root = dv_root()
    ir = cv2.imread(str(root / "ir/images/val" / fname))
    rgb = cv2.imread(str(root / "rgb/images/val" / fname))
    if ir is None or rgb is None:
        raise FileNotFoundError(f"missing pair for {stem}")
    ir = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    if cond != "clean":
        spec = tc.eval_spec(stem, cond)
        seed = tc.seed_for(tc.PARAMS_BASE, cond, stem)
        boxes = _label_boxes(stem, ir.shape[0], ir.shape[1]) \
            if any(f in tc.BOX_AWARE for f, _ in spec) else None
        out = tc.apply_chain(ir[..., 0], spec, seed, boxes_xyxy=boxes)
        if getattr(out, "ndim", 0) == 3:
            out = out[..., 0]
        ir = np.stack([out] * 3, axis=-1)
    if ir_override is not None:
        ir = ir_override(stem, ir)
    return ir, rgb


def letterbox_sq(img: np.ndarray, size: int = 640):
    h, w = img.shape[:2]
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, img.shape[2]), 114, dtype=np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = r
    return canvas, s, (dx, dy)


def iter_batches(entries, cond="clean", batch=16, ir_override=None, include_rgb=True):
    for i in range(0, len(entries), batch):
        chunk = entries[i:i + batch]
        arrs, metas, stems = [], [], []
        for image_id, stem, fname in chunk:
            ir, rgb = load_pair(stem, fname, cond, ir_override=ir_override)
            li, s, (dx, dy) = letterbox_sq(ir)
            parts = [li]
            if include_rgb:
                lr, _, _ = letterbox_sq(rgb)
                parts.append(lr)
            x = np.concatenate(parts, axis=2) if len(parts) > 1 else li
            arrs.append(x)
            metas.append((s, dx, dy, image_id))
            stems.append(stem)
        x6 = torch.from_numpy(np.stack(arrs).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        yield stems, x6.contiguous(), metas


def predict_batch(model, x6, metas, conf=0.001, iou=0.6, max_det=100):
    """Run YOLO predict on a tensor batch; return COCO dets in original coords."""
    res = model.predict(x6, imgsz=640, conf=conf, iou=iou, max_det=max_det, verbose=False)
    out = []
    for r, (s, dx, dy, image_id) in zip(res, metas):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.detach().cpu().numpy()
        confs = r.boxes.conf.detach().cpu().numpy()
        clss = r.boxes.cls.detach().cpu().numpy().astype(int)
        for (x1, y1, x2, y2), cf, cl in zip(xyxy, confs, clss):
            ox1, oy1 = (x1 - dx) / s, (y1 - dy) / s
            ox2, oy2 = (x2 - dx) / s, (y2 - dy) / s
            bw, bh = max(0.0, ox2 - ox1), max(0.0, oy2 - oy1)
            out.append({"image_id": int(image_id), "category_id": int(cl) + 1,
                        "bbox": [float(ox1), float(oy1), float(bw), float(bh)],
                        "score": round(float(cf), 6)})
    return out


def run_condition(model, entries, cond="clean", batch=16, ir_override=None,
                  include_rgb=True, predict_fn=None):
    dets = []
    for stems, x6, metas in iter_batches(entries, cond, batch, ir_override, include_rgb):
        if predict_fn is not None:
            dets.extend(predict_fn(model, x6, metas))
        else:
            dets.extend(predict_batch(model, x6, metas))
    return dets
