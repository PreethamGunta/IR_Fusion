#!/usr/bin/env python3
"""S2 crossover leakage audit (A5).

Two checks:
1. AP(S2, severity 3) vs AP(clean) for a model; leak if a model trained with
   S2 scores *above* its clean AP on S2.
2. Placebo boxes: S2 applied to random boxes with the GT size distribution must
   not raise the detector's false-positive rate relative to clean.

S2 stays a stress row unless check 1 passes.
"""
from __future__ import annotations

import argparse
import json
import sys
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
from tbench.metrics import match_once  # noqa: E402
from eval.coco_eval import evaluate  # noqa: E402


def _preds(model, arrays, device, batch=16):
    import torch
    out = []
    for c0 in range(0, len(arrays), batch):
        t = torch.from_numpy(np.stack(arrays[c0:c0 + batch]))[:, None].repeat(1, 3, 1, 1)
        res = model.predict(t, imgsz=640, conf=0.001, iou=0.6, max_det=100,
                            device=device, verbose=False)
        for off, r in enumerate(res):
            b = r.boxes
            if b is None or len(b) == 0:
                continue
            xy = b.xyxy.cpu().tolist()
            for j in range(len(b)):
                x1, y1, x2, y2 = xy[j]
                out.append({"image_id": c0 + off,
                            "category_id": int(b.cls[j].item()) + 1,
                            "bbox": [round(x1, 2), round(y1, 2),
                                     round(x2 - x1, 2), round(y2 - y1, 2)],
                            "score": round(float(b.conf[j].item()), 6)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val"], default="val")
    ap.add_argument("--dataset-root", default=str(EXP09 / "data" / "dronevehicle_v2" / "yolo"))
    ap.add_argument("--gt", default=str(EXP09 / "results" / "gt" / "dv_v2_ir_val.json"))
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--placebo-per-image", type=int, default=10)
    ap.add_argument("--trained-with-s2", action="store_true")
    ap.add_argument("--tol", type=float, default=0.005)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from ultralytics import YOLO

    root = Path(args.dataset_root)
    imgs = sorted((root / "ir" / "images" / args.split).glob("*.jpg"))[:args.limit]
    gt = json.loads(Path(args.gt).read_text())
    ids = set(range(len(imgs)))
    gt = {"images": [i for i in gt["images"] if i["id"] in ids],
          "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
          "categories": gt["categories"]}

    model = YOLO(args.weights)
    clean_imgs = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in imgs]
    clean_preds = _preds(model, clean_imgs, args.device)
    s2_imgs = [tc.corrupt(g, "S2_crossover", 3,
                          tc.seed_for(tc.PARAMS_BASE, "fam:S2_crossover:sev:3", p.stem),
                          boxes_xyxy=[[0.2 * g.shape[1], 0.2 * g.shape[0],
                                        0.6 * g.shape[1], 0.6 * g.shape[0]]])
               for p, g in zip(imgs, clean_imgs)]
    s2_preds = _preds(model, s2_imgs, args.device)

    clean_ap = evaluate(gt, clean_preds)["AP"]
    s2_ap = evaluate(gt, s2_preds)["AP"]

    sizes = []
    for a in gt["annotations"]:
        _, _, w, h = a["bbox"]
        sizes.append((w, h))
    sizes = np.asarray(sizes) if sizes else np.asarray([[16, 16]])
    rng = np.random.default_rng(tc.PARAMS_BASE)
    placebo_imgs = []
    for g in clean_imgs:
        pboxes = []
        for _ in range(args.placebo_per_image):
            w, h = sizes[int(rng.integers(0, len(sizes)))]
            x = float(rng.uniform(0, max(1, g.shape[1] - w)))
            y = float(rng.uniform(0, max(1, g.shape[0] - h)))
            pboxes.append([x, y, x + w, y + h])
        placebo_imgs.append(tc.corrupt(g, "S2_crossover", 3,
                                       tc.seed_for(tc.PARAMS_BASE, "placebo", len(placebo_imgs)),
                                       boxes_xyxy=pboxes))
    placebo_preds = _preds(model, placebo_imgs, args.device)

    mc = match_once(gt, clean_preds)
    mp = match_once(gt, placebo_preds)
    fp_clean = int((~mc["tp"]).sum())
    fp_placebo = int((~mp["tp"]).sum())
    leak = bool(args.trained_with_s2 and s2_ap > clean_ap + args.tol)
    out = {"run": args.run, "weights": args.weights, "split": args.split,
           "n_images": len(imgs), "clean_AP": clean_ap, "S2_AP": s2_ap,
           "S2_minus_clean": s2_ap - clean_ap,
           "trained_with_s2": bool(args.trained_with_s2),
           "leakage": leak, "tolerance": args.tol,
           "placebo": {"per_image": args.placebo_per_image,
                       "FP_clean": fp_clean, "FP_placebo": fp_placebo,
                       "FP_ratio": (fp_placebo / fp_clean) if fp_clean else None},
           "decision": ("LEAK" if leak else "NO_LEAK_STRESS_ONLY")}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
