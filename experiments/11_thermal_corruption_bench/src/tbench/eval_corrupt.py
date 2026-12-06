#!/usr/bin/env python3
"""Evaluate a detector over ThermalChain conditions (node-2 CLI contract).

Images are read fresh with ``cv2.imread``, corrupted on the fly from fixed
seeds, predicted through the stock rect letterbox path, and scored only with
``experiments/09_graph_fusion/src/eval/coco_eval.py::evaluate``.

    python .../eval_corrupt.py \
      --weights <best.pt|.engine> --split val --protocol full \
      --dataset-root <DV_ROOT> --gt <dv_v2_ir_val.json> \
      --out results/<run>_val_full.json

Per-condition predictions and scores are cached under
``results/preds/<run>/<split>/`` so a 24 h job can resume condition by
condition.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
for p in (str(EXP / "src"), str(EXP09 / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import tcorrupt as tc  # noqa: E402
from tbench.metrics import (aggregate, best_f1_threshold, conditions_for,  # noqa: E402
                            day_night_ids, match_once, parse_condition,
                            recall_at, subset_gt)
from eval.coco_eval import evaluate  # noqa: E402

_LABEL_DIR: Path | None = None
_IMAGE_IDS: dict[str, int] = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resume_ready(preds_file: Path, score_file: Path) -> bool:
    """A condition is finished only when both preds and score exist."""
    return preds_file.exists() and score_file.exists()


def check_lock(lock_path, weights_sha: str) -> dict:
    """Refuse a test score unless its LOCK matches weights/params/split."""
    if not lock_path:
        raise SystemExit("REFUSING test scoring without --lock")
    lock = json.loads(Path(lock_path).read_text())
    if lock.get("weights_sha256") != weights_sha:
        raise SystemExit("LOCK weights sha does not match --weights")
    if lock.get("params_sha") != tc.PARAMS_SHA:
        raise SystemExit("LOCK params_sha does not match PARAMS_SHA")
    if lock.get("split_sha") != tc.SPLIT_SHA:
        raise SystemExit("LOCK split_sha does not match SPLIT_SHA")
    return lock


_IMAGE_SIZE = (640, 512)
_GT_BOXES: dict[int, list] = {}


def _init_worker(label_dir: str, boxes_json: str | None, image_size) -> None:
    global _LABEL_DIR, _GT_BOXES, _IMAGE_SIZE
    _LABEL_DIR = Path(label_dir)
    _IMAGE_SIZE = tuple(image_size)
    if boxes_json:
        with open(boxes_json) as f:
            _GT_BOXES = {int(k): v for k, v in json.load(f).items()}
    else:
        _GT_BOXES = {}


def _seed_for_cond(cond: str, stem: str) -> int:
    if cond == "clean":
        return 0
    if cond == "mixed_seen_val":
        return tc.seed_for(tc.PARAMS_BASE, "mixed_seen_val", stem)
    p = cond.split(":")
    if p[0] == "fam":
        return tc.seed_for(tc.PARAMS_BASE, cond, p[1], int(p[3]), stem)
    return tc.seed_for(tc.PARAMS_BASE, cond, stem)


def _work(task):
    idx, path, cond, seed = task
    stem = Path(path).stem
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"cannot read {path}")
    if cond == "clean":
        return idx, img
    spec = tc.eval_spec(stem, cond)
    boxes = _GT_BOXES.get(idx) if any(f in tc.BOX_AWARE for f, _ in spec) else None
    out = tc.apply_chain(img, spec, seed, boxes_xyxy=boxes)
    if out.ndim == 3:
        out = out[..., 0]
    return idx, out


def _predict(model, arrays: list[np.ndarray], args) -> list:
    import torch

    shapes = {a.shape for a in arrays}
    if len(shapes) == 1:
        t = torch.from_numpy(np.stack(arrays))[:, None].repeat(1, 3, 1, 1)
        return model.predict(t, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                             max_det=100, device=args.device, half=False,
                             verbose=False)
    return model.predict(arrays, imgsz=args.imgsz, conf=args.conf,
                         iou=args.iou, max_det=100, device=args.device,
                         half=False, batch=args.batch, verbose=False)


def _export(results, ids: list[int]) -> list[dict]:
    preds = []
    for i, res in zip(ids, results):
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        xyxy = boxes.xyxy.cpu().tolist()
        for j in range(len(boxes)):
            x1, y1, x2, y2 = xyxy[j]
            preds.append({
                "image_id": int(i),
                "category_id": int(boxes.cls[j].item()) + 1,
                "bbox": [round(x1, 2), round(y1, 2),
                         round(x2 - x1, 2), round(y2 - y1, 2)],
                "score": round(float(boxes.conf[j].item()), 6),
            })
    return preds


def _resolve_run(args) -> str:
    if args.run:
        return args.run
    w = Path(args.weights)
    if w.parent.name == "weights":
        return w.parent.parent.name
    return w.stem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--protocol", required=True,
                    choices=["clean", "sev135", "full", "mixed_seen_val",
                             "chain_all", "dvc"])
    ap.add_argument("--dataset-root", default=os.environ.get(
        "DV_ROOT", str(EXP09 / "data" / "dronevehicle_v2" / "yolo")))
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock", default=None)
    ap.add_argument("--conditions", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-day-night", action="store_true")
    ap.add_argument("--maxdet300", choices=["auto", "on", "off"], default="auto",
                    help="also score maxDet=300 when any image has >100 GT boxes")
    ap.add_argument("--preds-dir", default=None)
    args = ap.parse_args()

    root = Path(args.dataset_root)
    imgs = sorted((root / "ir" / "images" / args.split).glob("*.jpg"))
    if args.limit:
        imgs = imgs[:args.limit]
    if not imgs:
        raise SystemExit(f"no images under {root}/ir/images/{args.split}")
    gt_full = json.loads(Path(args.gt).read_text())
    if args.limit:
        gt = subset_gt(gt_full, set(range(len(imgs))))
    else:
        gt = gt_full
        if len(gt["images"]) != len(imgs):
            raise SystemExit(f"GT has {len(gt['images'])} images, tree has {len(imgs)}")
    from collections import Counter
    _counts = Counter(a["image_id"] for a in gt["annotations"])
    max_gt = int(max(_counts.values())) if _counts else 0
    use300 = args.maxdet300 == "on" or (args.maxdet300 == "auto" and max_gt > 100)
    # image_id == sorted index; verify the first/last names agree with GT.
    for i in (0, len(imgs) - 1):
        if gt["images"][i]["file_name"] != imgs[i].name:
            raise SystemExit(f"GT image {i} is {gt['images'][i]['file_name']}, "
                             f"tree has {imgs[i].name}")

    run = _resolve_run(args)
    weights = Path(args.weights)
    wsha = _sha256(weights)
    if args.split == "test":
        check_lock(args.lock, wsha)

    grid = conditions_for(args.protocol) if args.conditions is None else \
        [c.strip() for c in args.conditions.split(",") if c.strip()]
    work = list(grid)
    if "clean" not in work:
        work.insert(0, "clean")

    preds_root = Path(args.preds_dir) if args.preds_dir else (
        EXP / "results" / "preds" / run / args.split)
    preds_root.mkdir(parents=True, exist_ok=True)

    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights))
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    try:
        git_sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout.strip()
    except Exception:
        git_sha = "unknown"

    label_dir = root / "ir" / "labels" / args.split
    # Frame size is derived from the first image, never hard-coded.
    probe = cv2.imread(str(imgs[0]), cv2.IMREAD_GRAYSCALE)
    if probe is None:
        raise SystemExit(f"cannot read {imgs[0]}")
    h_img, w_img = probe.shape
    boxes_json = None
    box_conds = [c for c in work if parse_condition(c) and
                 parse_condition(c)[0] in tc.BOX_AWARE] or \
        [c for c in work if c.startswith("chain:")]
    if box_conds:
        boxes_json = str(preds_root.parent / f"_boxes_{args.split}.json")
        boxes = {}
        for i, p in enumerate(imgs):
            lp = label_dir / f"{p.stem}.txt"
            if not lp.exists():
                boxes[i] = []
                continue
            bb = []
            for line in lp.read_text().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, cx, cy, bw, bh = (float(v) for v in parts[:5])
                bb.append([(cx - bw / 2) * w_img, (cy - bh / 2) * h_img,
                           (cx + bw / 2) * w_img, (cy + bh / 2) * h_img])
            boxes[i] = bb
        Path(boxes_json).write_text(json.dumps(boxes))

    def _run_condition(cond: str) -> tuple[dict, list[dict]]:
        pf = preds_root / f"{cond}.json"
        sf = preds_root / f"{cond}.score.json"
        if resume_ready(pf, sf):
            try:
                return json.loads(sf.read_text()), json.loads(pf.read_text())
            except Exception:
                pass
        preds = None
        if pf.exists():
            try:
                preds = json.loads(pf.read_text())
            except Exception:
                preds = None
        if preds is None:
            tasks = [(i, str(p), cond, _seed_for_cond(cond, p.stem))
                     for i, p in enumerate(imgs)]
            preds = []
            ctx = mp.get_context("fork")
            with ctx.Pool(args.workers, initializer=_init_worker,
                          initargs=(str(label_dir), boxes_json, (w_img, h_img))) as pool:
                batch = []
                for idx, arr in pool.imap(_work, tasks, chunksize=4):
                    batch.append((idx, arr))
                    if len(batch) >= args.batch:
                        ids = [b[0] for b in batch]
                        res = _predict(model, [b[1] for b in batch], args)
                        preds.extend(_export(res, ids))
                        batch = []
                if batch:
                    ids = [b[0] for b in batch]
                    res = _predict(model, [b[1] for b in batch], args)
                    preds.extend(_export(res, ids))
            tmp = pf.with_suffix(".tmp")
            tmp.write_text(json.dumps(preds))
            os.replace(tmp, pf)
        rec = evaluate(gt, preds, conf=0.001, max_det=100)
        if use300:
            r300 = evaluate(gt, preds, conf=0.001, max_det=300)
            rec["maxdet300"] = {"AP": r300["AP"], "AP50": r300["AP50"]}
        tmp = sf.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, sf)
        return rec, preds

    per_condition: dict = {}
    chain_conditions: dict = {}
    mixed_ap = None
    scored: dict[str, dict] = {}
    day_night_map = None if args.no_day_night else day_night_ids(root, args.split)
    dn_scores = {"day": {}, "night": {}} if day_night_map else None

    t_start = time.time()
    for cond in work:
        t0 = time.time()
        rec, preds = _run_condition(cond)
        scored[cond] = rec
        famsev = parse_condition(cond)
        if cond == "clean":
            pass
        elif famsev:
            fam, sev = famsev
            per_condition.setdefault(fam, {})[str(sev)] = rec
        elif cond == "mixed_seen_val":
            mixed_ap = rec["AP"]
            per_condition[cond] = {"mixed": rec}
        else:
            chain_conditions[cond] = rec
        if dn_scores is not None and (famsev or cond == "clean"):
            for key, idset in (("day", day_night_map["day"]),
                               ("night", day_night_map["night"])):
                if idset:
                    sub = [p for p in preds if p["image_id"] in idset]
                    dn_scores[key][cond] = evaluate(subset_gt(gt, idset), sub,
                                                    conf=0.001, max_det=100)["AP"]
        print(f"[eval_corrupt] {run} {args.split} {cond}: "
              f"AP {rec['AP']:.4f} AP50 {rec['AP50']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    clean = scored["clean"]
    agg = aggregate(per_condition, clean["AP"])

    # Silent-failure curve: freeze the clean-optimal score threshold.
    clean_match = match_once(gt, json.loads((preds_root / "clean.json").read_text()))
    thr, clean_f1 = best_f1_threshold(clean_match)
    recall = {"thr": thr, "clean_F1": clean_f1, "per_condition": {}}
    for cond in work:
        mm = match_once(gt, json.loads((preds_root / f"{cond}.json").read_text()))
        recall["per_condition"][cond] = recall_at(mm, thr)

    out = {
        "run": run,
        "split": args.split,
        "protocol": args.protocol,
        "weights": str(weights),
        "weights_sha256": wsha,
        "params_sha": tc.PARAMS_SHA,
        "split_sha": tc.SPLIT_SHA,
        "git_sha": git_sha,
        "gpu": gpu,
        "clean": clean,
        "per_condition": per_condition,
        "chain_conditions": chain_conditions,
        "mixed_seen_val_AP": mixed_ap,
        **agg,
        "recall_at_clean_thr": recall,
        "day_night": dn_scores or {"day": {}, "night": {}},
        "n_images": len(imgs),
        "max_gt_per_image": max_gt,
        "maxdet100_primary": True,
        "maxdet300_reported": bool(use300),
        "wall_s": round(time.time() - t_start, 1),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    print(f"[eval_corrupt] wrote {out_path}  (mPC={out['mPC']:.4f})")


if __name__ == "__main__":
    main()
