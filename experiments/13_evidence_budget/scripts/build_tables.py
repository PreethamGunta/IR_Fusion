#!/usr/bin/env python3
"""Build per-object d' tables for X02 (real DV or synthetic smoke)."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import dprime, imageio_dv, objects, paths, table  # noqa: E402
from ebudget.dprime import LOG_CLIP  # noqa: E402

_G = {}


def _sanitise(cond: str) -> str:
    return cond.replace(":", "_").replace("/", "_")


def _init_worker(boxes, attrs, cond, estimators, ref_ids):
    _G["boxes"] = boxes
    _G["attrs"] = attrs
    _G["cond"] = cond
    _G["est"] = estimators
    _G["ref"] = ref_ids


def _row_for(img, idx, stem, cond, item, others, attrs, estimators, ref_ids):
    from tbench.eval_corrupt import _seed_for_cond

    box = (item[2], item[3], item[4], item[5])
    row = {"image_id": int(idx), "gt_id": int(item[0]), "cond": cond,
           "family": "clean" if cond == "clean" else cond.split(":")[1],
           "sev": 0 if cond == "clean" else int(cond.split(":")[3])}
    if "obs" in estimators:
        d = dprime.dprime_obs(img, box, others)
        row.update({"d_obs_pw": d["d_pw"], "d_obs_npw": d["d_npw"],
                    "log10_obs_pw": d["log10_pw"], "log10_obs_npw": d["log10_npw"],
                    "signed_contrast": d["signed_contrast"], "mu_in": d["mu_in"],
                    "mu_ring": d["mu_ring"], "sigma_ring": d["sigma_ring"],
                    "z_obs": d["z_obs"], "size": d["size"],
                    "n_patches": d["n_patches"], "band0": d["band0"],
                    "band1": d["band1"], "band2": d["band2"], "band3": d["band3"]})
    if "fast" in estimators:
        df, sc = dprime.dprime_fast(img, box, others)
        row["d_fast"] = df
        row["log10_fast"] = float(np.clip(np.log10(max(df, 1e-12)), *LOG_CLIP))
        row.setdefault("signed_contrast", sc)
    if "ref" in estimators and int(idx) in ref_ids:
        if cond == "clean":
            fam, sev = "identity", 0
        else:
            fam, sev = row["family"], row["sev"]
        dr = dprime.dprime_ref(img, fam, sev, _seed_for_cond(cond, stem), box, others)
        row["d_ref_pw"] = dr["d_pw"]
        row["d_ref_npw"] = dr["d_npw"]
    a = attrs.get((int(idx), int(item[0])), {})
    for k in ("cls", "day", "aspect", "dense", "row_context", "edge", "w", "h"):
        if k in a:
            row[k] = a[k]
    return row


def _task(args):
    idx, path, items = args
    cond = _G["cond"]
    stem = Path(path).stem
    boxes_xyxy = [list(it[2:6]) for it in items]
    img = imageio_dv.corrupt_like_eval(path, idx, cond, boxes_xyxy=boxes_xyxy)
    rows = []
    for item in items:
        others = [tuple(o[2:6]) for o in items if o[0] != item[0]]
        rows.append(_row_for(img, idx, stem, cond, item, others, _G["attrs"],
                             _G["est"], _G["ref"]))
    return rows


def _conditions(spec: str) -> list[str]:
    from tbench.metrics import conditions_for

    s = spec.strip()
    if s in ("clean", "full", "sev135"):
        return conditions_for(s)
    return [c.strip() for c in s.split(",") if c.strip()]


def _expand_est(s: str):
    return [x.strip() for x in s.split(",") if x.strip()]


def _meta(out_dir, conds, est, split):
    import tcorrupt as tc

    meta_path = out_dir / "meta.json"
    meta = {"params_sha": tc.PARAMS_SHA, "split": split, "conditions": conds,
            "estimators": est}
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("params_sha") != tc.PARAMS_SHA:
            print(f"BLOCKED: {meta_path} has params_sha {old.get('params_sha')} "
                  f"!= {tc.PARAMS_SHA}; move the old dir")
            raise SystemExit(4)
    meta_path.write_text(json.dumps(meta, indent=1))


def _synthetic_images(n, seed=1234):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(int(n)):
        H, W = 256, 320
        img = rng.normal(80, 4, (H, W))
        yy = np.linspace(0, 1, H)[:, None]
        img = img + 30 * yy
        boxes = []
        n_obj = int(rng.integers(5, 11))
        for k in range(n_obj):
            cx = int(rng.integers(30, W - 30))
            cy = int(rng.integers(30, H - 30))
            s = float(rng.uniform(2.0, 6.0))
            amp = float(rng.uniform(12, 40)) * (1 if rng.random() < 0.7 else -1)
            y0, y1 = max(0, int(cy - 4 * s)), min(H, int(cy + 4 * s))
            x0, x1 = max(0, int(cx - 4 * s)), min(W, int(cx + 4 * s))
            gy, gx = np.mgrid[y0:y1, x0:x1]
            img[y0:y1, x0:x1] += amp * np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) /
                                              (2 * s * s))
            hw = max(8.0, 3 * s)
            boxes.append([k, 1, cx - hw, cy - hw, cx + hw, cy + hw])
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        out.append((img, boxes))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--conditions", default="clean")
    ap.add_argument("--estimators", default="obs,fast")
    ap.add_argument("--ref-limit", type=int, default=300)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--require-lock", action="store_true")
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args()

    est = _expand_est(args.estimators)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.require_lock and not args.synthetic:
        paths.require_locked_params()
    conds = _conditions(args.conditions)
    if args.synthetic and args.conditions.strip() == "clean":
        conds = ["clean", "fam:D1_netd:sev:3", "fam:O1_defocus:sev:3"]
    _meta(out_dir, conds, est, args.split)

    if args.synthetic:
        print(f"SYNTHETIC {args.synthetic} images -> {out_dir}")
        synth = _synthetic_images(args.synthetic)
        attrs = {}
        for i, (_, boxes) in enumerate(synth):
            for b in boxes:
                attrs[(i, b[0])] = {"cls": int(b[1]), "day": 1, "aspect": 1.0,
                                    "dense": 0, "row_context": 0, "edge": 0,
                                    "w": b[4] - b[2], "h": b[5] - b[3]}
        for cond in conds:
            fp = out_dir / f"dprime_{args.split}_{_sanitise(cond)}.csv.gz"
            if fp.exists():
                continue
            rows = []
            for i, (clean, items) in enumerate(synth):
                if cond == "clean":
                    img = clean
                else:
                    import tcorrupt as tc
                    fam, sev = cond.split(":")[1], int(cond.split(":")[3])
                    seed = tc.seed_for(tc.PARAMS_BASE, "synth", cond, i)
                    img = tc.corrupt(clean, fam, sev, seed)
                for item in items:
                    others = [tuple(o[2:6]) for o in items if o[0] != item[0]]
                    rows.append(_row_for(img, i, f"synth{i:03d}", cond, item,
                                         others, attrs, est, set(range(len(synth)))))
            table.write_rows(fp, rows)
        (out_dir / "DONE").write_text("synthetic\n")
        return 0

    split = args.split
    attrs_list = objects.build_attrs(split)
    attrs = {(a["image_id"], a["gt_id"]): a for a in attrs_list}
    table.write_rows(out_dir / f"attrs_{split}.csv.gz", attrs_list)

    imgs = imageio_dv.list_images(split)
    if not imgs:
        print(f"BLOCKED: no images under {paths.dv_root()}/ir/images/{split}")
        return 4
    gt = imageio_dv.load_gt_boxes(split)
    perm = np.random.default_rng(0).permutation(len(imgs))
    ref_ids = set(int(i) for i in perm[:args.ref_limit])
    from tbench.eval_corrupt import _seed_for_cond
    from tbench.metrics import parse_condition
    import tcorrupt as tc

    for cond in conds:
        fp = out_dir / f"dprime_{split}_{_sanitise(cond)}.csv.gz"
        partial = fp.with_suffix(".partial.csv.gz")
        if fp.exists():
            continue
        if paths.time_guard():
            return 3
        rows: list[dict] = []
        ctx = mp.get_context("fork")
        tasks = [(i, str(p), gt.get(i, [])) for i, p in enumerate(imgs)]
        # box-aware condition needs GT boxes for corruption
        with ctx.Pool(args.workers, initializer=_init_worker,
                      initargs=(gt, attrs, cond, est, ref_ids)) as pool:
            aborted = False
            for k, chunk in enumerate(pool.imap(_task, tasks, chunksize=8)):
                rows.extend(chunk)
                if k % 64 == 0 and paths.time_guard():
                    pool.terminate()
                    aborted = True
                    break
        if aborted:
            if rows:
                table.write_rows(partial, rows)
            return 3
        table.write_rows(fp, rows)
        print(f"[x02] {cond}: {len(rows)} objects -> {fp.name}", flush=True)
    (out_dir / "DONE").write_text(
        json.dumps({"params_sha": tc.PARAMS_SHA, "conditions": conds}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
