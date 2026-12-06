#!/usr/bin/env python3
"""Paired (IR+RGB) regret grid on the square 640x640 letterbox path.

The IR half is corrupted **before** the letterbox by overriding
``load_image``; the RGB half is stressed after letterboxing (zeros / blur /
shift), matching the existing 09 stress test.  Boxes are mapped back with
``eval.geometry.unletterbox``.

    python eval_paired_corrupt.py --out results/regret_val.json \
      --ir-conditions clean,fam:D1_netd:sev:3 --rgb-modes clean,missing,blur3 \
      --model e00=<path>:3 --model e14=<path>:6
"""
from __future__ import annotations

import argparse
import json
import os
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
from tbench.metrics import conditions_for, day_night_ids, subset_gt  # noqa: E402
from eval.coco_eval import evaluate  # noqa: E402
from eval.geometry import unletterbox  # noqa: E402
from gfyolo.paired_dataset import PairedYOLODataset, make_paired_dataset  # noqa: E402


class CorruptIRPaired(PairedYOLODataset):
    """Paired dataset whose IR half is corrupted pre-letterbox."""

    ir_cond: str = "clean"
    ir_seed_base: int = 0

    def _boxes_xyxy(self, i: int):
        lp = Path(self.label_files[i])
        if not lp.exists():
            return []
        h, w = self.im_hw0[i] if self.im_hw0[i] is not None else (512, 640)
        out = []
        for line in lp.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            _, cx, cy, bw, bh = (float(v) for v in parts[:5])
            out.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                        (cx + bw / 2) * w, (cy + bh / 2) * h])
        return out

    def load_image(self, i):
        im, h0, w0 = super().load_image(i)
        # Copy before corrupting: the loader caches this buffer.
        im = im.copy()
        cond = str(self.ir_cond)
        if cond == "clean":
            return im, h0, w0
        stem = Path(self.im_files[i]).stem
        spec = tc.eval_spec(stem, cond)
        seed = tc.seed_for(tc.PARAMS_BASE, cond, stem)
        boxes = self._boxes_xyxy(i) if any(f in tc.BOX_AWARE for f, _ in spec) else None
        out = tc.apply_chain(im[..., 0], spec, seed, boxes_xyxy=boxes)
        if out.ndim == 3:
            out = out[..., 0]
        im[..., 0] = out
        im[..., 1] = out
        im[..., 2] = out
        return im, h0, w0


def perturb_rgb(rgb: np.ndarray, mode: str) -> np.ndarray:
    if mode == "clean":
        return rgb
    if mode == "missing":
        return np.zeros_like(rgb)
    if mode == "blur3":
        return np.stack([cv2.GaussianBlur(c, (0, 0), 3.0, 3.0) for c in rgb])
    if mode == "shift16":
        h, w = rgb.shape[1:]
        m = np.float32([[1, 0, 16], [0, 1, 16]])
        return np.stack([cv2.warpAffine(c, m, (w, h), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
                         for c in rgb])
    raise ValueError(mode)


def infer_channels(model) -> int:
    try:
        layer = model.model.model[0]
        conv = getattr(layer, "conv", None)
        if conv is not None:
            return int(conv.in_channels)
    except Exception:
        pass
    return 3


def parse_models(specs: list[str]) -> dict[str, tuple[Path, int]]:
    out = {}
    for s in specs:
        name, path = s.split("=", 1)
        ch = None
        if ":" in path and path.rsplit(":", 1)[-1].isdigit():
            path, ch = path.rsplit(":", 1)
            ch = int(ch)
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"missing weights for {name}: {p}")
        out[name] = (p, ch or 0)
    return out


def _load_preds(pf: Path):
    if not pf.exists():
        return None
    try:
        d = json.loads(pf.read_text())
        return d if isinstance(d, list) else None
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val"], default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=path[:channels]")
    ap.add_argument("--ir-conditions", default="clean")
    ap.add_argument("--ir-protocol", default=None,
                    choices=["clean", "sev135", "full"],
                    help="enumerate IR conditions from a protocol instead of --ir-conditions")
    ap.add_argument("--rgb-modes", default="clean,missing,blur3")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    models = parse_models(args.models)
    ir_conds = (conditions_for(args.ir_protocol) if args.ir_protocol
                else [c.strip() for c in args.ir_conditions.split(",") if c.strip()])
    if "clean" not in ir_conds:
        ir_conds = ["clean"] + ir_conds
    rgb_modes = [c.strip() for c in args.rgb_modes.split(",") if c.strip()]

    ds = make_paired_dataset(
        str(EXP09 / "configs" / "dronevehicle_v2_paired.yaml"),
        str(EXP09 / "configs" / "dronevehicle_v2_rgb.yaml"),
        args.split, mode="val", imgsz=640, batch=args.batch)
    ds.__class__ = CorruptIRPaired
    ds.ir_cond = "clean"
    ds.ir_seed_base = tc.PARAMS_BASE
    n = len(ds) if not args.limit else min(args.limit, len(ds))
    order = [Path(ds.im_files[i]).name for i in range(n)]
    dv_imgs = sorted((Path(os.environ.get(
        "DV_ROOT", str(EXP09 / "data" / "dronevehicle_v2" / "yolo")))
        / "ir" / "images" / args.split).glob("*.jpg"))
    if [p.name for p in dv_imgs[:n]] != order:
        raise SystemExit("paired dataset order does not match the DV tree")

    gt_full = json.loads((EXP09 / "results" / "gt" /
                          f"dv_v2_ir_{args.split}.json").read_text())
    gt = subset_gt(gt_full, set(range(n))) if args.limit else gt_full
    dn = day_night_ids(Path(os.environ.get(
        "DV_ROOT", str(EXP09 / "data" / "dronevehicle_v2" / "yolo"))), args.split)

    report = {"split": args.split, "n_images": n,
              "ir_conditions": ir_conds, "rgb_modes": rgb_modes,
              "day_night_threshold": dn["threshold"], "models": {},
              "rescue": {}, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                      time.gmtime())}
    preds_root = EXP / "results" / "preds" / "paired"
    preds_root.mkdir(parents=True, exist_ok=True)

    for name, (wpath, ch_hint) in models.items():
        yolo = YOLO(str(wpath))
        ch = ch_hint or infer_channels(yolo)
        report["models"][name] = {"weights": str(wpath), "channels": ch,
                                  "cells": {}}
        for ir_cond in ir_conds:
            for rgb_mode in rgb_modes:
                if ch == 3 and rgb_mode != "clean":
                    continue  # RGB is not an input to an IR-only detector
                ds.ir_cond = ir_cond
                ds.ims = [None] * len(ds)  # invalidate the IR image cache
                key = f"{ir_cond}__{rgb_mode}"
                pf = preds_root / name / args.split / f"{key}.json"
                pf.parent.mkdir(parents=True, exist_ok=True)
                preds = _load_preds(pf)
                t0 = time.time()
                if preds is None:
                    preds = []
                    for c0 in range(0, n, args.batch):
                        tensors, shapes, ids = [], [], []
                        for i in range(c0, min(c0 + args.batch, n)):
                            s = ds[i]
                            img = s["img"].numpy().copy()
                            ids.append(i)
                            shapes.append(tuple(s["ori_shape"]))
                            if ch == 3:
                                tensors.append(torch.from_numpy(img[:3]))
                            else:
                                img[3:6] = perturb_rgb(img[3:6], rgb_mode)
                                tensors.append(torch.from_numpy(img))
                        out = yolo.predict(torch.stack(tensors), imgsz=640,
                                           conf=0.001, iou=0.6, max_det=100,
                                           device=args.device, verbose=False)
                        for i, res, shape in zip(ids, out, shapes):
                            b = res.boxes
                            if b is None or len(b) == 0:
                                continue
                            xy = unletterbox(b.xyxy.clone(), shape[0], shape[1],
                                             imgsz=640).cpu().tolist()
                            for j in range(len(b)):
                                x1, y1, x2, y2 = xy[j]
                                preds.append({
                                    "image_id": int(i),
                                    "category_id": int(b.cls[j].item()) + 1,
                                    "bbox": [round(x1, 2), round(y1, 2),
                                             round(x2 - x1, 2), round(y2 - y1, 2)],
                                    "score": round(float(b.conf[j].item()), 6)})
                    tmp = pf.with_suffix(".tmp")
                    tmp.write_text(json.dumps(preds))
                    os.replace(tmp, pf)
                else:
                    print(f"[paired] resume {name} {key} ({len(preds)} preds)",
                          flush=True)
                rec = evaluate(gt, preds, conf=0.001, max_det=100)
                rec["role"] = "control" if ir_cond == "clean" else "robustness"
                rec["wall_s"] = round(time.time() - t0, 1)
                rec["day"] = evaluate(subset_gt(gt, dn["day"]),
                                      [p for p in preds if p["image_id"] in dn["day"]])["AP"] \
                    if dn["day"] else None
                rec["night"] = evaluate(subset_gt(gt, dn["night"]),
                                        [p for p in preds if p["image_id"] in dn["night"]])["AP"] \
                    if dn["night"] else None
                report["models"][name]["cells"][key] = rec
                print(f"[paired] {name:14s} {key:42s} AP {rec['AP']:.4f} "
                      f"| day {rec['day']} night {rec['night']}", flush=True)
        del yolo
        torch.cuda.empty_cache()

    # Rescue = E14(clean RGB + corrupted IR) - E00(corrupted IR).
    ref = next((m for m in models if m.startswith("e14")), None)
    base = next((m for m in models if m.startswith("e00")), None)
    if ref and base:
        for ir_cond in ir_conds:
            k_ref = f"{ir_cond}__clean"
            k_base = f"{ir_cond}__clean"
            a = report["models"][ref]["cells"].get(k_ref)
            b = report["models"][base]["cells"].get(k_base)
            if a and b:
                report["rescue"][ir_cond] = {
                    "all": a["AP"] - b["AP"],
                    "day": (a["day"] - b["day"]) if a["day"] is not None and b["day"] is not None else None,
                    "night": (a["night"] - b["night"]) if a["night"] is not None and b["night"] is not None else None,
                }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"[paired] wrote {out}")


if __name__ == "__main__":
    main()
