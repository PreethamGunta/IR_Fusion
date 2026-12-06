"""Matching, FPPI operating points and per-object hit tables."""
from __future__ import annotations

import numpy as np

from . import paths


def _xywh_to_xyxy(a):
    a = np.asarray(a, dtype=np.float64)
    out = a.copy()
    out[:, 2] = a[:, 0] + a[:, 2]
    out[:, 3] = a[:, 1] + a[:, 3]
    return out


def iou_matrix(gt_boxes, det_boxes) -> np.ndarray:
    g = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    d = np.asarray(det_boxes, dtype=np.float64).reshape(-1, 4)
    if len(g) == 0 or len(d) == 0:
        return np.zeros((len(g), len(d)))
    ix1 = np.maximum(g[:, None, 0], d[None, :, 0])
    iy1 = np.maximum(g[:, None, 1], d[None, :, 1])
    ix2 = np.minimum(g[:, None, 2], d[None, :, 2])
    iy2 = np.minimum(g[:, None, 3], d[None, :, 3])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    ag = np.clip(g[:, 2] - g[:, 0], 0, None) * np.clip(g[:, 3] - g[:, 1], 0, None)
    ad = np.clip(d[:, 2] - d[:, 0], 0, None) * np.clip(d[:, 3] - d[:, 1], 0, None)
    union = ag[:, None] + ad[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_greedy(gt_boxes, dets, iou_thr=0.5):
    """Class-agnostic greedy matching in descending score order.

    ``dets`` is (N,5): x1,y1,x2,y2,score.  Returns ``det_is_tp`` aligned with
    score-sorted detections and ``gt_best_det_index`` (index into that sorted
    list, -1 if unmatched).
    """
    dets = np.asarray(dets, dtype=np.float64).reshape(-1, 5)
    n = len(dets)
    if n == 0:
        return np.zeros(0, dtype=bool), np.full(len(gt_boxes), -1, dtype=int)
    order = np.argsort(-dets[:, 4], kind="stable")
    sd = dets[order]
    iou = iou_matrix(gt_boxes, sd[:, :4])
    used = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(n, dtype=bool)
    gt_best = np.full(len(gt_boxes), -1, dtype=int)
    for j in range(n):
        if len(gt_boxes) == 0:
            break
        col = iou[:, j].copy()
        col[used] = -1.0
        gi = int(np.argmax(col))
        if col[gi] >= iou_thr:
            used[gi] = True
            tp[j] = True
            gt_best[gi] = j
    return tp, gt_best


def fppi_threshold(det_scores_all, det_is_tp_all, n_images: int, fppi: float) -> float:
    scores = np.asarray(det_scores_all, dtype=np.float64)
    tp = np.asarray(det_is_tp_all, dtype=bool)
    if len(scores) == 0:
        return 1.0
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    t = tp[order].astype(np.float64)
    fp = np.cumsum(1.0 - t)
    budget = float(fppi) * max(1, int(n_images))
    ok = np.nonzero(fp <= budget)[0]
    if len(ok) == 0:
        return float(np.nextafter(np.max(s), np.inf))
    k = int(ok[-1])
    return float(s[k])


def _image_key(gt_json):
    return {int(i["id"]): i for i in gt_json["images"]}


def _gt_by_image(gt_json):
    out: dict[int, list[dict]] = {}
    for a in gt_json["annotations"]:
        out.setdefault(int(a["image_id"]), []).append(a)
    return out


def _dets_by_image(preds):
    out: dict[int, list[dict]] = {}
    for p in preds:
        out.setdefault(int(p["image_id"]), []).append(p)
    return out


def _dets_array(rows):
    rows = sorted(rows, key=lambda r: -float(r.get("score", 0.0)))
    if not rows:
        return np.zeros((0, 5))
    xy = _xywh_to_xyxy([[r["bbox"][0], r["bbox"][1], r["bbox"][2], r["bbox"][3]]
                        for r in rows])
    sc = np.array([[float(r.get("score", 0.0))] for r in rows])
    return np.concatenate([xy, sc], axis=1)


def hits_table(gt_json, preds, fppi=(0.1, 0.3, 1.0), iou_thr=0.5) -> list[dict]:
    gt_img = _gt_by_image(gt_json)
    det_img = _dets_by_image(preds)
    n_images = len(gt_json["images"])

    all_scores, all_tp = [], []
    per_image = {}
    for iid in sorted(gt_img):
        gts = gt_img[iid]
        gb = np.array([[a["bbox"][0], a["bbox"][1],
                        a["bbox"][0] + a["bbox"][2],
                        a["bbox"][1] + a["bbox"][3]] for a in gts], dtype=np.float64)
        rows = det_img.get(iid, [])
        d = _dets_array(rows)
        tp, best = match_greedy(gb, d, iou_thr=iou_thr)
        order = np.argsort(-d[:, 4], kind="stable") if len(d) else np.array([], int)
        sd = d[order] if len(d) else d
        per_image[iid] = (gts, gb, sd, tp, best)
        all_scores.append(sd[:, 4] if len(sd) else np.zeros(0))
        all_tp.append(tp)

    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    tps = np.concatenate(all_tp) if all_tp else np.zeros(0, dtype=bool)
    taus = {f: fppi_threshold(scores, tps, n_images, f) for f in fppi}

    out = []
    for iid in sorted(per_image):
        gts, gb, sd, tp, best = per_image[iid]
        for gi, a in enumerate(gts):
            matched = best[gi]
            mscore = float(sd[matched, 4]) if matched >= 0 else -1.0
            iou = iou_matrix(gb[gi:gi + 1], sd[:, :4]).ravel() if len(sd) else np.zeros(0)
            bi = int(np.argmax(iou)) if len(iou) else -1
            row = {
                "image_id": int(iid), "gt_id": int(a["id"]),
                "best_iou": float(iou[bi]) if bi >= 0 else 0.0,
                "best_score": float(sd[bi, 4]) if bi >= 0 else -1.0,
                "tau01": float(taus[0.1]),
            }
            for f, key in zip(fppi, ("hit01", "hit03", "hit10")):
                row[key] = int(matched >= 0 and mscore >= float(taus[f]))
            out.append(row)
    return out


def r0_check(gt_json, preds_clean) -> float:
    import sys

    from eval.coco_eval import evaluate

    return float(evaluate(gt_json, preds_clean, conf=0.001, max_det=100)["AP"])
