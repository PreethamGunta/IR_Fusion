"""pred_stats: duplicate rate, recall, dense/sparse AP, post-hoc NMS (Survivor A)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np


def _iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _xywh(p):
    x, y, w, h = p["bbox"]
    return [x, y, x + w, y + h]


def duplicate_rate(preds_by_image: dict, gt_by_image: dict, score_min=0.25) -> float:
    """Same-class pairs IoU>0.5 & score>thr, per GT box (mean over images)."""
    vals = []
    for iid, preds in preds_by_image.items():
        ps = [p for p in preds if float(p["score"]) > score_min]
        pairs = 0
        for i in range(len(ps)):
            for j in range(i + 1, len(ps)):
                if ps[i]["category_id"] == ps[j]["category_id"] and \
                        _iou(_xywh(ps[i]), _xywh(ps[j])) > 0.5:
                    pairs += 1
        n = len(gt_by_image.get(iid, []))
        vals.append(pairs / n if n else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def recall_at(preds_by_image: dict, gt_by_image: dict, score_min=0.25, iou_thr=0.5) -> float:
    """Greedy class-aware one-to-one recall at score threshold."""
    hit = total = 0
    for iid, gts in gt_by_image.items():
        ps = sorted([p for p in preds_by_image.get(iid, [])
                     if float(p["score"]) > score_min], key=lambda p: -float(p["score"]))
        used = set()
        for g in gts:
            gb = [g["bbox"][0], g["bbox"][1],
                  g["bbox"][0] + g["bbox"][2], g["bbox"][1] + g["bbox"][3]]
            found = False
            for k, p in enumerate(ps):
                if k in used or p["category_id"] != g["category_id"]:
                    continue
                if _iou(_xywh(p), gb) >= iou_thr:
                    used.add(k); found = True; break
            hit += int(found); total += 1
    return hit / total if total else 0.0


def subset_gt(gt: dict, image_ids: set) -> dict:
    g = copy.deepcopy(gt)
    g["images"] = [im for im in gt["images"] if im["id"] in image_ids]
    g["annotations"] = [a for a in gt["annotations"] if a["image_id"] in image_ids]
    return g


def dense_sparse(gt: dict, dense_min=30, sparse_max=10) -> tuple[set, set]:
    counts: dict[int, int] = {}
    for a in gt["annotations"]:
        counts[a["image_id"]] = counts.get(a["image_id"], 0) + 1
    dense = {i for i, c in counts.items() if c >= dense_min}
    sparse = {im["id"] for im in gt["images"]
              if counts.get(im["id"], 0) < sparse_max}
    return dense, sparse


def subset_ap(gt: dict, preds: list, image_ids: set, evaluate_fn) -> float:
    sub_gt = subset_gt(gt, image_ids)
    sub_preds = [p for p in preds if p["image_id"] in image_ids]
    return float(evaluate_fn(sub_gt, sub_preds, conf=0.001, max_det=100)["AP"])


def posthoc_nms(preds_by_image: dict, iou_thr=0.7) -> dict:
    """Class-wise batched NMS (torchvision) per image."""
    import torch
    from torchvision.ops import batched_nms
    out = {}
    for iid, preds in preds_by_image.items():
        if not preds:
            out[iid] = []
            continue
        boxes = torch.tensor([_xywh(p) for p in preds], dtype=torch.float32)
        scores = torch.tensor([float(p["score"]) for p in preds], dtype=torch.float32)
        cats = torch.tensor([int(p["category_id"]) for p in preds], dtype=torch.int64)
        keep = batched_nms(boxes, scores, cats, iou_thr).tolist()
        out[iid] = [preds[k] for k in keep]
    return out


def load_preds_dir(preds_dir) -> dict:
    """{image_id: [dets]} from a preds dir of per-condition COCO JSONs (first file)."""
    files = sorted(Path(preds_dir).glob("*.json"))
    if not files:
        return {}
    data = json.loads(files[0].read_text())
    by: dict[int, list] = {}
    for p in data:
        by.setdefault(int(p["image_id"]), []).append(p)
    return by


def gt_by_image(gt: dict) -> dict:
    by: dict[int, list] = {}
    for a in gt["annotations"]:
        by.setdefault(int(a["image_id"]), []).append(a)
    return by
