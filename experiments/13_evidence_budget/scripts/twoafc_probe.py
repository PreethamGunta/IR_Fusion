#!/usr/bin/env python3
"""2AFC present/absent probe over erased objects (sets d_star for H3)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import dprime, imageio_dv, infer, objects, paths, synth, table, twoafc  # noqa: E402
import tcorrupt as tc  # noqa: E402


def _san(cond):
    return cond.replace(":", "_").replace("/", "_")


def _parse_cond(cond):
    if cond == "clean":
        return "clean", 0
    p = cond.split(":")
    return p[1], int(p[3])


def _select(items, idx, cond):
    rng = np.random.default_rng(tc.seed_for(tc.PARAMS_BASE, "2afc_select", idx, cond))
    return twoafc.select_objects(items, rng, max_obj=8, size_range=(8, 128), gap=4)


def _rows_for_image(present, absent, items, idx, cond, dets_p, dets_a):
    fam, sev = _parse_cond(cond)
    chosen = _select(items, idx, cond)
    rows = []
    for it in chosen:
        box = tuple(it[2:6]) if len(it) == 6 else tuple(it)
        others = [tuple(o[2:6]) for o in items if o is not it]
        d = dprime.dprime_obs(present, box, others)
        df, _ = dprime.dprime_fast(present, box, others)
        sp = twoafc.object_score(dets_p, box)
        sa = twoafc.object_score(dets_a, box)
        correct = 1.0 if sp > sa else (0.0 if sp < sa else 0.5)
        gid = int(it[0]) if len(it) == 6 else -1
        rows.append({"image_id": int(idx), "gt_id": gid, "cond": cond,
                     "family": fam, "sev": sev,
                     "d_obs_npw": d["d_npw"], "d_obs_pw": d["d_pw"],
                     "d_fast": df, "signed_contrast": d["signed_contrast"],
                     "size": d["size"], "s_present": sp, "s_absent": sa,
                     "correct": correct})
    return rows


def _run_synthetic(args, model, conds):
    images = synth.make_images(args.synthetic)
    out_dir = Path(args.out_dir)
    for cond in conds:
        fp = out_dir / f"{_san(cond)}.csv.gz"
        if fp.exists():
            continue
        pres, absn, ids = [], [], []
        for i, (clean, items) in enumerate(images):
            boxes = [tuple(it[2:6]) for it in items]
            present = synth.corrupt(clean, *_parse_cond(cond), tc.seed_for(
                tc.PARAMS_BASE, "2afc", cond, i)) if cond != "clean" else clean
            erased = twoafc.erase(clean, boxes, tc.seed_for(
                tc.PARAMS_BASE, "2afc_erase", cond, i))
            absent = synth.corrupt(erased, *_parse_cond(cond), tc.seed_for(
                tc.PARAMS_BASE, "2afc", cond, i)) if cond != "clean" else erased
            pres.append(present)
            absn.append(absent)
            ids.append(i)
        dp = infer.predict_arrays(model, pres, ids, batch=16, device=args.device,
                                  max_det=300)
        da = infer.predict_arrays(model, absn, ids, batch=16, device=args.device,
                                  max_det=300)
        by_p = {i: [] for i in ids}
        by_a = {i: [] for i in ids}
        for p in dp:
            by_p[int(p["image_id"])].append(p)
        for p in da:
            by_a[int(p["image_id"])].append(p)
        rows = []
        for i, (clean, items) in enumerate(images):
            present = pres[i]
            rows.extend(_rows_for_image(present, absn[i], items, i, cond,
                                        by_p[i], by_a[i]))
        table.write_rows(fp, rows)
        print(f"[2AFC] SYNTHETIC {cond}: {len(rows)} objects", flush=True)
    (out_dir / "DONE").write_text("synthetic\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--conditions", default="clean,SEEN:1-5")
    ap.add_argument("--n-images", type=int, default=600)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--require-lock", action="store_true")
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.require_lock and not args.synthetic:
        paths.require_locked_params()
    conds = synth.expand_conditions(args.conditions)
    model = infer.load_model(args.weights)

    if args.synthetic:
        print(f"SYNTHETIC 2AFC run={args.run} n={args.synthetic}")
        return _run_synthetic(args, model, conds)

    gt = imageio_dv.load_gt_boxes("val")
    imgs = imageio_dv.list_images("val")
    perm = np.random.default_rng(0).permutation(len(imgs))
    ids = [int(i) for i in perm[:args.n_images]]
    for cond in conds:
        if paths.time_guard():
            return 3
        fp = out_dir / f"{_san(cond)}.csv.gz"
        if fp.exists():
            continue
        pres, absn = [], []
        for idx in ids:
            boxes = [tuple(b[2:6]) for b in gt.get(idx, [])]
            present = imageio_dv.corrupt_like_eval(imgs[idx], idx, cond,
                                                  boxes_xyxy=boxes)
            clean = cv2.imread(str(imgs[idx]), cv2.IMREAD_GRAYSCALE)
            erased = twoafc.erase(clean, boxes, tc.seed_for(
                tc.PARAMS_BASE, "2afc_erase", cond, idx))
            stem = imgs[idx].stem
            absent = imageio_dv.corrupt_array_like_eval(erased, stem, cond,
                                                        boxes_xyxy=boxes)
            pres.append(present)
            absn.append(absent)
        dp = infer.predict_arrays(model, pres, ids, batch=16, device=args.device,
                                  max_det=300)
        da = infer.predict_arrays(model, absn, ids, batch=16, device=args.device,
                                  max_det=300)
        by_p = {i: [] for i in ids}
        by_a = {i: [] for i in ids}
        for p in dp:
            by_p[int(p["image_id"])].append(p)
        for p in da:
            by_a[int(p["image_id"])].append(p)
        rows = []
        for k, idx in enumerate(ids):
            rows.extend(_rows_for_image(pres[k], absn[k], gt.get(idx, []), idx,
                                        cond, by_p[idx], by_a[idx]))
        table.write_rows(fp, rows)
        print(f"[2AFC] {args.run} {cond}: {len(rows)} objects", flush=True)
    (out_dir / "DONE").write_text(f"{args.run}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
