"""Inference helpers built on the frozen eval_corrupt prediction path."""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import tempfile
from pathlib import Path

import numpy as np

from . import paths
from .imageio_dv import list_images


def load_model(weights):
    from ultralytics import YOLO

    return YOLO(str(weights))


def _run_predict(model, arrays, args):
    import torch

    if not arrays:
        return []
    shapes = {a.shape for a in arrays}
    if len(shapes) == 1:
        t = torch.from_numpy(np.stack(arrays))[:, None].repeat(1, 3, 1, 1)
        return model.predict(t, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                             max_det=args.max_det, device=args.device, half=False,
                             verbose=False)
    return model.predict(arrays, imgsz=args.imgsz, conf=args.conf,
                         iou=args.iou, max_det=args.max_det, device=args.device,
                         half=False, batch=args.batch, verbose=False)


def _export(results, ids: list[int]) -> list[dict]:
    from tbench.eval_corrupt import _export as export

    return export(results, ids)


def predict_arrays(model, arrays, ids, imgsz=640, conf=0.001, iou=0.6,
                   device="0", batch=16, max_det=100) -> list[dict]:
    """Predict on a list of uint8 arrays; returns COCO-style xywh detections."""
    args = argparse.Namespace(imgsz=imgsz, conf=conf, iou=iou, device=device,
                              batch=batch, max_det=max_det)
    out: list[dict] = []
    for i in range(0, len(arrays), max(1, batch)):
        chunk = arrays[i:i + batch]
        cid = ids[i:i + batch]
        out.extend(_export(_run_predict(model, chunk, args), cid))
    return out


# --- transform pool -------------------------------------------------------
_TRANSFORM = None


def _init_transform(transform) -> None:
    global _TRANSFORM
    _TRANSFORM = transform


def _work_transform(task):
    import cv2
    from tbench.eval_corrupt import _seed_for_cond

    idx, path, cond = task
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    stem = Path(path).stem
    if cond == "clean":
        return idx, img
    out = _TRANSFORM(img, stem, idx)
    if out.ndim == 3:
        out = out[..., 0]
    return idx, np.ascontiguousarray(out, dtype=np.uint8)


def run_transform(weights, split, transform, tag, preds_json, workers=12,
                  batch=16, limit=0, device="0", imgsz=640, conf=0.001,
                  iou=0.6, seed_cond=None) -> Path:
    """Corrupt with ``transform(img, stem, idx)`` and cache predictions.

    Skips when ``preds_json`` already exists.  Writes atomically.
    """
    preds_json = Path(preds_json)
    if preds_json.exists():
        return preds_json
    imgs = list_images(split)
    if limit:
        imgs = imgs[:limit]
    if not imgs:
        raise SystemExit(f"no images for split {split}")
    model = load_model(weights)
    args = argparse.Namespace(imgsz=imgsz, conf=conf, iou=iou,
                              device=device, batch=batch, max_det=100)
    tasks = [(i, str(p), tag) for i, p in enumerate(imgs)]
    preds: list[dict] = []
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init_transform, initargs=(transform,)) as pool:
        buf = []
        for idx, arr in pool.imap(_work_transform, tasks, chunksize=4):
            buf.append((idx, arr))
            if len(buf) >= batch:
                preds.extend(_export(_run_predict(
                    model, [b[1] for b in buf], args), [b[0] for b in buf]))
                buf = []
        if buf:
            preds.extend(_export(_run_predict(
                model, [b[1] for b in buf], args), [b[0] for b in buf]))
    preds_json.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(preds_json.parent), suffix=".tmp")
    os.close(fd)
    import json

    Path(tmp).write_text(json.dumps(preds))
    os.replace(tmp, preds_json)

    # score file, mirroring eval_corrupt's resume contract
    score = preds_json.with_name(preds_json.stem + ".score.json")
    try:
        import json as _j

        from eval.coco_eval import evaluate

        gt = _j.loads(paths.gt_path(split).read_text())
        rec = evaluate(gt, preds, conf=0.001, max_det=100)
        score.write_text(_j.dumps(rec, indent=1))
    except Exception as exc:  # scoring is best-effort for transforms
        score.write_text(f'{{"error": "{exc}"}}')
    return preds_json
