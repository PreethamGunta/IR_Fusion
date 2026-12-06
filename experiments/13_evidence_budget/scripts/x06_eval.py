#!/usr/bin/env python3
"""X06 observer-noise evaluation (W grid, then pre-registered structured sigmas)."""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import dprime, imageio_dv, infer, observer_noise, paths, synth, table  # noqa: E402
from ebudget.outcomes import hits_table  # noqa: E402
import tcorrupt as tc  # noqa: E402


def _noise_transform(img, stem, idx, family="W", sigma=0.0, draw=0):
    seed = tc.seed_for(tc.PARAMS_BASE, "x06", family, float(sigma), int(draw), stem)
    return observer_noise.add_noise(img, family, float(sigma), seed)


def _pred_rows_from_images(images, boxes, family, sigma):
    """d' predictions for every object of every clean image at one sigma."""
    out = {}
    for idx, img in images:
        items = boxes.get(idx, [])
        for it in items:
            box = tuple(it[2:6])
            others = [tuple(o[2:6]) for o in items if o[0] != it[0]]
            dpw, dnpw = dprime.predict_under_noise(img, box, others, family, sigma)
            out[(idx, int(it[0]))] = (dpw, dnpw)
    return out


def _write_condition(out_dir, tag, preds, gt, pred_rows, sigma, draw):
    hits = hits_table(gt, preds, fppi=(0.1,))
    rows = []
    for h in hits:
        key = (int(h["image_id"]), int(h["gt_id"]))
        dpw, dnpw = pred_rows.get(key, (np.nan, np.nan))
        rows.append({"image_id": key[0], "gt_id": key[1], "sigma": float(sigma),
                     "draw": int(draw), "hit01": int(h["hit01"]),
                     "d_pw_pred": float(dpw), "d_npw_pred": float(dnpw),
                     "cond": tag, "family": tag.split(":")[1]})
    from eval.coco_eval import evaluate

    rec = evaluate(gt, preds, conf=0.001, max_det=100)
    table.write_rows(out_dir / f"{tag.replace(':','_')}.csv.gz", rows)
    return {"AP": rec["AP"], "AP50": rec["AP50"], "n_objects": len(rows)}


def _sigmas(args):
    if args.sigmas_from:
        d = json.loads(Path(args.sigmas_from).read_text())
        fam = (d.get("families", {}) or {}).get(args.family.upper(), {})
        if fam.get("status") == "dropped" or "sigma_star" not in fam:
            return None
        s = float(fam["sigma_star"])
        return sorted(set([round(s, 4), round(s / 2, 4), round(2 * s, 4)])), 3
    vals = [float(x) for x in args.sigmas.split(",") if x.strip()]
    return vals, int(args.draws)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--run", required=True)
    ap.add_argument("--family", choices=["W", "CS", "RS", "PF"], required=True)
    ap.add_argument("--sigmas", default="0,2,4,8,12,16,24,32")
    ap.add_argument("--draws", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sigmas-from", default=None)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = _sigmas(args)
    if spec is None:
        (out_dir / "SKIPPED").write_text(f"{args.family} dropped in sigma selection\n")
        (out_dir / "DONE").write_text("skipped\n")
        print(f"[x06] {args.family} dropped; SKIPPED")
        return 0
    sigmas, draws = spec
    model = infer.load_model(args.weights)

    per_cond = {}
    if args.synthetic:
        print(f"SYNTHETIC X06 run={args.run} family={args.family} n={args.synthetic}")
        simgs = synth.make_images(args.synthetic)
        gt = synth.gt_json(simgs)
        images = [(i, img) for i, (img, _) in enumerate(simgs)]
        boxes = {i: items for i, (_, items) in enumerate(simgs)}
        for sigma in sigmas:
            if paths.time_guard():
                return 3
            pred_rows = _pred_rows_from_images(images, boxes, args.family, sigma)
            for draw in range(draws):
                tag = f"obs:{args.family}:{sigma:g}:{draw}"
                pres = []
                for i, (clean, items) in enumerate(simgs):
                    seed = tc.seed_for(tc.PARAMS_BASE, "x06synth", args.family,
                                       sigma, draw, i)
                    pres.append(observer_noise.add_noise(clean, args.family, sigma, seed))
                ids = list(range(len(pres)))
                preds = infer.predict_arrays(model, pres, ids, batch=16,
                                             device=args.device)
                per_cond[tag] = _write_condition(out_dir, tag, preds, gt, pred_rows,
                                                 sigma, draw)
                print(f"[x06] SYNTHETIC {tag} AP={per_cond[tag]['AP']:.4f}", flush=True)
        (out_dir / "DONE").write_text(f"synthetic {args.family}\n")
        (out_dir / "per_cond.json").write_text(json.dumps(per_cond, indent=1))
        return 0

    gt = json.loads(paths.gt_path("val").read_text())
    img_paths = imageio_dv.list_images("val")
    boxes = imageio_dv.load_gt_boxes("val")
    for sigma in sigmas:
        if paths.time_guard():
            return 3
        images = []
        for idx, p in enumerate(img_paths):
            images.append((idx, cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)))
        pred_rows = _pred_rows_from_images(images, boxes, args.family, sigma)
        for draw in range(draws):
            tag = f"obs:{args.family}:{sigma:g}:{draw}"
            preds_json = out_dir / "preds" / f"{tag.replace(':','_')}.json"
            transform = functools.partial(_noise_transform, family=args.family,
                                          sigma=float(sigma), draw=int(draw))
            infer.run_transform(args.weights, "val", transform, tag, preds_json,
                                workers=args.workers, device=args.device)
            preds = json.loads(preds_json.read_text())
            per_cond[tag] = _write_condition(out_dir, tag, preds, gt, pred_rows,
                                             sigma, draw)
            print(f"[x06] {args.run} {tag} AP={per_cond[tag]['AP']:.4f}", flush=True)
        images = None
    (out_dir / "per_cond.json").write_text(json.dumps(per_cond, indent=1))
    (out_dir / "DONE").write_text(f"{args.run} {args.family}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
