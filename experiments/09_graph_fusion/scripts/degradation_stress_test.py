#!/usr/bin/env python3
"""RGB degradation stress test on the DroneVehicle validation split.

For E10/E30 (paired 6-channel models) and E00 (IR-only control) this measures
AP50-95 / AP50 on:

  clean        - unmodified input
  blackout      - RGB channels set to 0 (true black, uint8 space)
  blur3         - Gaussian blur, sigma = 3.0, applied to RGB only
  shift6        - RGB spatially translated by dx = dy = 6 px (border replicate)

split by day/night using the same rule as the oracle analysis: mean RGB
luminance, threshold = the train-split median stored in
`results/oracle_dv_val.json` (77.5). Predictions and metrics are written under
`results/` so every number is traceable to an artifact.

    python scripts/degradation_stress_test.py --out results/degradation_stress_test.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(EXP / "src"))

MODELS = {
    # label: (project, run, channels)
    "e00_ir": ("runs", "e00_ir", 3),
    "e10_v2_100ep": ("runs", "e10_v2_100ep", 6),
    "e30_v2_100ep": ("runs", "e30_v2_100ep", 6),
}
CONDITIONS = ("clean", "blackout", "blur3", "shift6")


def perturb(rgb: np.ndarray, cond: str) -> np.ndarray:
    """rgb: uint8 [3, H, W] (model input frame)."""
    if cond == "clean":
        return rgb
    if cond == "blackout":
        return np.zeros_like(rgb)
    if cond == "blur3":
        out = np.stack([cv2.GaussianBlur(c, (0, 0), sigmaX=3.0, sigmaY=3.0)
                        for c in rgb])
        return out
    if cond == "shift6":
        h, w = rgb.shape[1:]
        m = np.float32([[1, 0, 6], [0, 1, 6]])
        return np.stack([cv2.warpAffine(c, m, (w, h),
                                        flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
                         for c in rgb])
    raise ValueError(cond)


def luminance(path: Path) -> float:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return float(img.mean())


def subset_gt(gt: dict, ids: set[int]) -> dict:
    return {
        "images": [i for i in gt["images"] if i["id"] in ids],
        "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
        "categories": gt["categories"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/degradation_stress_test.json")
    ap.add_argument("--preds-dir", default="results/preds/stress")
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N images")
    ap.add_argument("--models", default="",
                    help="comma list (default: e00_ir,e10_v2_100ep,e30_v2_100ep)")
    ap.add_argument("--conditions", default="",
                    help="comma list (default: all)")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    from eval.coco_eval import evaluate
    from eval.geometry import unletterbox
    from gfyolo.dv_coco import split_images
    from gfyolo.paired_dataset import make_paired_dataset

    models = [m.strip() for m in args.models.split(",") if m.strip()] \
        or list(MODELS)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()] \
        or list(CONDITIONS)

    gt = json.loads((EXP / f"results/gt/dv_v2_ir_{args.split}.json").read_text())
    oracle = json.loads((EXP / "results/oracle_dv_val.json").read_text())
    thr = float(oracle["thresholds"]["day_night_luminance_thr"])

    ir_imgs = split_images("ir", args.split)
    rgb_imgs = split_images("rgb", args.split)
    assert [p.name for p in ir_imgs] == [p.name for p in rgb_imgs], \
        "IR/RGB file lists differ - pairing is broken"
    ids = {p.name: i for i, p in enumerate(ir_imgs)}
    lums = {ids[p.name]: luminance(p) for p in rgb_imgs}
    day_ids = {i for i, l in lums.items() if l >= thr}
    night_ids = {i for i, l in lums.items() if l < thr}

    if args.limit:
        keep = set(range(min(args.limit, len(ir_imgs))))
        day_ids &= keep
        night_ids &= keep
        keep = day_ids | night_ids
    else:
        keep = set(ids.values())

    ds = make_paired_dataset(str(EXP / "configs/dronevehicle_v2_paired.yaml"),
                             str(EXP / "configs/dronevehicle_v2_rgb.yaml"),
                             args.split, mode="val", imgsz=640,
                             batch=args.batch)
    # dataset order == sorted image list == COCO ids
    order = {Path(ds[i]["im_file"]).name: i for i in range(len(ds))}

    preds_dir = EXP / args.preds_dir
    preds_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = EXP / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset": "DroneVehicle", "split": args.split,
        "n_images": len(keep),
        "day_night_threshold": thr,
        "day_night_rule": oracle["thresholds"].get("day_night_thr_source"),
        "n_day": len(day_ids), "n_night": len(night_ids),
        "conditions": {
            "clean": "unmodified",
            "blackout": "RGB channels = 0 (uint8 space)",
            "blur3": "Gaussian blur on RGB, sigma=3.0",
            "shift6": "RGB translated dx=dy=6 px, border replicate",
        },
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {},
    }

    subsets = {"all": keep, "day": day_ids, "night": night_ids}
    keep_sorted = sorted(keep)
    for label in models:
        project, run, ch = MODELS[label]
        weights = EXP / project / run / "weights" / "best.pt"
        if not weights.exists():
            raise SystemExit(f"missing checkpoint: {weights}")
        yolo = YOLO(str(weights))
        report["models"][label] = {}
        # E00 is IR-only: RGB perturbations are not applicable.
        conds = ["clean"] if ch == 3 else conditions
        for cond in conds:
            preds = []
            t0 = time.time()
            for k in range(0, len(keep_sorted), args.batch):
                batch_ids = keep_sorted[k:k + args.batch]
                tensors = []
                shapes = []
                for i in batch_ids:
                    b = ds[order[ir_imgs[i].name]]
                    img = b["img"].numpy()
                    if ch == 3:
                        img = img[:3]
                    else:
                        img[3:6] = perturb(img[3:6], cond)
                    tensors.append(torch.from_numpy(img))
                    shapes.append(tuple(b["ori_shape"]))
                out = yolo.predict(torch.stack(tensors), imgsz=640, conf=0.001,
                                   iou=0.6, max_det=100, device=args.device,
                                   verbose=False)
                for i, res, shape in zip(batch_ids, out, shapes):
                    boxes = res.boxes
                    if boxes is None or len(boxes) == 0:
                        continue
                    bxyxy = unletterbox(boxes.xyxy.clone(), shape[0], shape[1],
                                        imgsz=640).cpu().tolist()
                    for j in range(len(boxes)):
                        x1, y1, x2, y2 = bxyxy[j]
                        preds.append({
                            "image_id": i,
                            "category_id": int(boxes.cls[j].item()) + 1,
                            "bbox": [round(x1, 2), round(y1, 2),
                                     round(x2 - x1, 2), round(y2 - y1, 2)],
                            "score": round(float(boxes.conf[j].item()), 6),
                        })
            pf = preds_dir / f"{label}_{cond}_{args.split}.json"
            pf.write_text(json.dumps(preds))
            rec = {}
            for name, idset in subsets.items():
                if not idset:
                    continue
                m = evaluate(subset_gt(gt, idset),
                             [p for p in preds if p["image_id"] in idset])
                rec[name] = {"AP": m["AP"], "AP50": m["AP50"],
                             "APs": m["APs"], "APm": m["APm"],
                             "APl": m["APl"],
                             "n_images": m["n_images"],
                             "n_predictions": m["n_predictions"]}
            rec["wall_s"] = round(time.time() - t0, 1)
            report["models"][label][cond] = rec
            day_ap = rec.get("day", {}).get("AP", float("nan"))
            night_ap = rec.get("night", {}).get("AP", float("nan"))
            print(f"[stress] {label:16s} {cond:9s} "
                  f"AP {rec['all']['AP']:.4f} / AP50 {rec['all']['AP50']:.4f} "
                  f"| day {day_ap:.4f} | night {night_ap:.4f}",
                  flush=True)
        out_path.write_text(json.dumps(report, indent=1))
        del yolo
        if args.device.isdigit():
            torch.cuda.empty_cache()
    print(f"[stress] wrote {out_path}")


if __name__ == "__main__":
    main()
