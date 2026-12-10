#!/usr/bin/env python3
"""survivor_b_eval.py — Survivor B modes: plain/swap/rev/temp2/temp4/eqpower/equiv."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(REPO / "experiments/09_graph_fusion/src"))

from privkd.survivor import attn_swap, eqpower, paired_io  # noqa: E402
from eval.coco_eval import evaluate as coco_evaluate  # noqa: E402

SEEN = ("S1_lowcontrast", "O1_defocus", "O3_biasfield", "D1_netd", "D2_stripes",
        "P1_agc", "T1_jpeg")
HELDOUT = ("S2_crossover", "A1_fog", "G1_altitude", "O2_inertia", "D3_pixelfpn",
           "D4_defects", "P2_hotsource", "T2_h264")
ALL15 = SEEN + HELDOUT


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _ap(gt, dets):
    return float(coco_evaluate(gt, dets, conf=0.001, max_det=100)["AP"])


def _run_mode(model, mode, entries, gt, ch, preds_dir: Path):
    def plain(model_, x6, metas):
        return paired_io.predict_batch(model_, x6, metas)

    def swap_rev(model_, x6_clean_batch, x6_deg_batch, metas):
        # handled by caller via paired passes; placeholder
        raise RuntimeError

    results = {}
    include_rgb = ch == 6
    conds = ["clean"] + [f"fam:{op}:sev:{s}" for op in ALL15 for s in (3, 5)]
    for cond in conds:
        if mode in ("swap", "rev"):
            dets = []
            deg_iter = list(paired_io.iter_batches(entries, cond, 16, None, include_rgb))
            clean_iter = list(paired_io.iter_batches(entries, "clean", 16, None, include_rgb))
            first, second = (clean_iter, deg_iter) if mode == "swap" else (deg_iter, clean_iter)
            for (_, x_first, _), (_, x_second, metas) in zip(first, second):
                store: dict = {}
                with attn_swap.record_attn(store):
                    paired_io.predict_batch(model, x_first, metas)
                with attn_swap.replay_attn(store):
                    dets.extend(paired_io.predict_batch(model, x_second, metas))
            results[cond] = _ap(gt, dets)
            continue
        if mode.startswith("temp"):
            T = float(mode.replace("temp", ""))
            dets = []
            with attn_swap.temperature(T):
                for _, x6, metas in paired_io.iter_batches(entries, cond, 16, None, include_rgb):
                    dets.extend(paired_io.predict_batch(model, x6, metas))
            results[cond] = _ap(gt, dets)
            continue
        dets = paired_io.run_condition(model, entries, cond, 16, None, include_rgb)
        results[cond] = _ap(gt, dets)
    return results


def _run_eqpower(model, name, entries, gt, ch, preds_dir: Path):
    out = {}
    include_rgb = ch == 6
    for art in eqpower.ARTS:
        for sigma in (8, 16):
            def ov(stem, im, art=art, sigma=sigma):
                r, _ = eqpower.apply_artifact(im, art, float(sigma), stem)
                return r
            dets = paired_io.run_condition(model, entries, "clean", 16, ov, include_rgb)
            out[f"{art}@{sigma}"] = _ap(gt, dets)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["plain", "swap", "rev", "temp2", "temp4", "eqpower", "equiv"])
    ap.add_argument("--model", required=True, help="<name>=<path>[:6|:3]")
    ap.add_argument("--ops", default="ALL15")
    ap.add_argument("--sevs", default="3,5")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    name, spec = args.model.split("=", 1)
    if ":" in spec and spec.rsplit(":", 1)[1] in ("3", "6"):
        path, ch = spec.rsplit(":", 1); ch = int(ch)
    else:
        path, ch = spec, 6
    gt = json.loads(paired_io.GT_PATH.read_text())
    entries = paired_io.val_stems(gt)
    if args.limit:
        entries = entries[:args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    preds_dir = out.parent / "preds" / f"{name}_{args.mode}"
    preds_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "equiv":
        from ultralytics import YOLO
        model = YOLO(path)
        dets = paired_io.run_condition(model, entries[:300], "clean", args.batch, None, ch == 6)
        sub_gt = {"images": [im for im in gt["images"] if im["id"] in {e[0] for e in entries[:300]}],
                  "annotations": [a for a in gt["annotations"] if a["image_id"] in {e[0] for e in entries[:300]}],
                  "categories": gt["categories"]}
        ap_io = _ap(sub_gt, dets)
        hp = out.with_name("equiv_harness.json")
        r = subprocess.run([sys.executable, str(REPO / "experiments/11_thermal_corruption_bench/src/tbench/eval_paired_corrupt.py"),
                            "--out", str(hp), "--models", f"{name}eq300={path}:{ch}",
                            "--ir-protocol", "clean", "--rgb-modes", "clean",
                            "--limit", "300", "--device", args.device],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:]); return 4
        summ = out.with_name("equiv_summary.json")
        subprocess.run([sys.executable, str(REPO / "experiments/11_thermal_corruption_bench/scripts/paired_metrics.py"),
                        "--input", str(hp), "--out", str(summ), "--report", str(out.with_name("equiv.md"))],
                       capture_output=True, text=True, check=False)
        ap_h = json.loads(summ.read_text())["clean_AP"] if summ.exists() else float("nan")
        rec = {"paired_io_AP": ap_io, "harness_clean_AP": ap_h,
               "diff_pp": abs(ap_io - ap_h) * 100}
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps(rec))
        return 0 if rec["diff_pp"] <= 0.1 else 4

    from ultralytics import YOLO
    model = YOLO(path)
    if args.mode == "eqpower":
        res = _run_eqpower(model, name, entries, gt, ch, preds_dir)
    else:
        res = _run_mode(model, args.mode, entries, gt, ch, preds_dir)
    rec = {"model": name, "mode": args.mode, "ckpt_sha256": _sha(Path(path)),
           "n_images": len(entries), "results": res}
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"model": name, "mode": args.mode, "cells": len(res)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
