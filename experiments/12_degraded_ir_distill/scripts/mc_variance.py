#!/usr/bin/env python3
"""Monte-Carlo ``Var(T|Z)`` estimate over the full 15 x 5 corruption grid.

For 500 val images per (family, severity) the frozen E00 reference runs on the
degraded view; the fitted probe predicts a log-variance at each location, and

    V_hat(f, s) = mean( exp(logvar) / v_l )

is the estimate used to test Proposition 1's inverted-U prediction (arm b - a
gain against V_hat across cells).

    python scripts/mc_variance.py --probe results/probe/clean_ir.pt \
        --out results/mc_variance.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

from dirkd import tcorrupt_shim as tc  # noqa: E402
from dirkd import paths  # noqa: E402
from dirkd.gfdata_shim import EXP09  # noqa: E402,F401
from dirkd.probe import ProbeBank, fold_of  # noqa: E402
from dirkd.teachers import build_teacher  # noqa: E402

IMGSZ = 640
PAD = 114


def letterbox(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    r = IMGSZ / max(h, w)
    nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
    im = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((IMGSZ, IMGSZ), PAD, dtype=np.uint8)
    top, left = (IMGSZ - nh) // 2, (IMGSZ - nw) // 2
    out[top:top + nh, left:left + nw] = im
    return np.repeat(out[..., None], 3, axis=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", default="results/mc_variance.json")
    ap.add_argument("--split", default="val")
    ap.add_argument("--images", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    root = paths.dv_root()
    imgs = sorted((root / "ir" / "images" / args.split).glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"no images under {root}/ir/images/{args.split}")
    n_take = args.limit or args.images
    imgs = imgs[:n_take]
    stems = [p.stem for p in imgs]
    folds = torch.tensor([fold_of(s) for s in stems], dtype=torch.long)

    ref = build_teacher("clean_ir", str(paths.ref_e00()), device=device)
    probe = ProbeBank.load(args.probe, map_location=device).to(device).eval()

    grid: dict = {}
    # S2_crossover is box-aware (A5: a stress row, not a primary metric); the
    # primary V_hat grid therefore excludes it rather than inventing boxes.
    families = [f for f in tc.FAMILIES if f not in tc.BOX_AWARE]
    conditions = [(f, s) for f in families for s in tc.SEVERITIES]
    for fam, sev in conditions:
        cond = f"fam:{fam}:sev:{sev}"
        sums = np.zeros(3, dtype=np.float64)
        counts = 0
        for start in range(0, len(imgs), args.batch):
            chunk = list(range(start, min(start + args.batch, len(imgs))))
            arrs, flds = [], []
            for i in chunk:
                p = imgs[i]
                img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                spec = tc.eval_spec(stems[i], cond)
                seed = tc.seed_for(tc.PARAMS_BASE, cond, fam, int(sev), stems[i])
                out = tc.apply_chain(img, spec, seed) if spec else img
                arrs.append(letterbox(out))
                flds.append(fold_of(stems[i]))
            x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).to(device)
            x = x.float() / 255.0
            fold_t = torch.tensor(flds, dtype=torch.long, device=device)
            with torch.no_grad():
                feats = [f.float() for f in ref(x)["feats"]]
                for l in range(3):
                    # per-fold logvar
                    lv = torch.empty(x.shape[0], 1, feats[l].shape[-2],
                                     feats[l].shape[-1], device=device)
                    for k in range(5):
                        sel = fold_t == k
                        if bool(sel.any()):
                            _m, lvv = probe.probes[k][l](feats[l][sel])
                            lv[sel] = lvv
                    ratio = probe.variance_ratio(lv, l)
                    sums[l] += float(ratio.mean()) * x.shape[0]
            counts += x.shape[0]
        rec = {f"P{3 + l}": float(sums[l] / max(counts, 1)) for l in range(3)}
        rec["mean"] = float(np.mean([rec[f"P{3 + l}"] for l in range(3)]))
        rec["n_images"] = counts
        grid.setdefault(fam, {})[str(sev)] = rec
        print(f"[mc_variance] {cond}: {rec['mean']:.4f}", flush=True)

    out = {
        "probe": str(args.probe),
        "split": args.split, "images": len(imgs),
        "params_sha": tc.PARAMS_SHA, "tcorrupt": tc.describe(),
        "grid": grid,
        "excluded_box_aware": list(tc.BOX_AWARE),
        "note": "V_hat = mean(exp(logvar)/v_l); higher = less recoverable. "
                "S2_crossover is excluded (A5 stress row).",
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[mc_variance] wrote {p}")


if __name__ == "__main__":
    main()
