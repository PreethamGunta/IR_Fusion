#!/usr/bin/env python3
"""15x15 operator similarity: Fourier footprint overlap and E00 CKA (P3-P5).

Part of queue item P9.  Runs on the validation split with ``--limit`` images
for the pilot; the locked run uses 500.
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
from tcorrupt.calibrate import radial_psd  # noqa: E402


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def _fourier_footprints(imgs: list[Path], severities=(3, 4, 5)) -> np.ndarray:
    feats = []
    for fam in tc.FAMILIES:
        acc = None
        for sev in severities:
            for k, p in enumerate(imgs):
                g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                boxes = None
                if fam in tc.BOX_AWARE:
                    boxes = [[0.25 * g.shape[1], 0.25 * g.shape[0],
                              0.5 * g.shape[1], 0.5 * g.shape[0]]]
                out = tc.corrupt(g, fam, sev, tc.seed_for(tc.PARAMS_BASE, fam, sev, k),
                                 boxes_xyxy=boxes)
                res = out.astype(np.float64) - g.astype(np.float64)
                psd = np.asarray(radial_psd(res)["power"], dtype=np.float64)
                acc = psd if acc is None else acc + psd
        acc = acc / max(1, len(imgs) * len(severities))
        feats.append(acc)
    return np.stack(feats)


def _flatten(x, dim: int = 4096, seed: int = 0) -> np.ndarray:
    x = x.detach().float().cpu().numpy().reshape(x.shape[0], -1)
    if x.shape[1] > dim:
        rng = np.random.default_rng(seed)
        idx = rng.choice(x.shape[1], size=dim, replace=False)
        x = x[:, idx]
    return x


def _cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(0, keepdims=True)
    y = y - y.mean(0, keepdims=True)
    xty = np.linalg.norm(x.T @ y, "fro") ** 2
    xtx = np.linalg.norm(x.T @ x, "fro")
    yty = np.linalg.norm(y.T @ y, "fro")
    den = xtx * yty
    return float(xty / den) if den > 0 else 0.0


def _cka_matrix(imgs: list[Path], weights: str, severities=(3,)) -> np.ndarray:
    import torch
    from ultralytics import YOLO

    model = YOLO(weights)
    net = model.model          # DetectionModel: handles Concat's list inputs
    net.eval()
    detect = net.model[-1]
    store = {}

    def hook(_m, inputs, _out):
        store["feat"] = list(inputs[0]) if isinstance(inputs, (list, tuple)) else [inputs]

    handle = detect.register_forward_hook(hook)
    clean_layers = [[], [], []]
    clean_done = False
    mats = np.zeros((len(tc.FAMILIES), 3))
    try:
        for fam in tc.FAMILIES:
            per_sev = []
            for sev in severities:
                layers = [[], [], []]
                for k, p in enumerate(imgs):
                    g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    boxes = [[0.25 * g.shape[1], 0.25 * g.shape[0],
                              0.5 * g.shape[1], 0.5 * g.shape[0]]] \
                        if fam in tc.BOX_AWARE else None
                    out = tc.corrupt(g, fam, sev,
                                     tc.seed_for(tc.PARAMS_BASE, fam, sev, k),
                                     boxes_xyxy=boxes)
                    x = np.repeat(out[..., None], 3, axis=2)
                    t = torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255.0
                    with torch.no_grad():
                        net(t)
                    fs = [_flatten(v, seed=k)[0] for v in store["feat"]]
                    if not clean_done:
                        for i in range(3):
                            clean_layers[i].append(fs[i])
                    for i in range(3):
                        layers[i].append(fs[i])
                clean_done = True
                per_sev.append([np.stack(layers[i]) for i in range(3)])
            vals = []
            for i in range(3):
                y = np.mean(np.stack([per_sev[s][i] for s in range(len(severities))]), 0)
                vals.append(_cka(np.stack(clean_layers[i]), y))
            mats[tc.FAMILIES.index(fam)] = vals
    finally:
        handle.remove()
    return mats.mean(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--weights", default=str(EXP09 / "runs" / "e00_ir" / "weights" / "best.pt"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    root = Path(args.dataset_root or (EXP09 / "data" / "dronevehicle_v2" / "yolo"))
    imgs = sorted((root / "ir" / "images" / args.split).glob("*.jpg"))[:args.limit]
    if not imgs:
        raise SystemExit("no images")

    ff = _fourier_footprints(imgs)
    sim_f = np.zeros((15, 15))
    for i in range(15):
        for j in range(15):
            sim_f[i, j] = _cosine(ff[i], ff[j])

    cka = _cka_matrix(imgs, args.weights)
    # Build a symmetric CKA similarity from the per-family CKA values.
    sim_c = np.zeros((15, 15))
    for i in range(15):
        for j in range(15):
            sim_c[i, j] = 1.0 - abs(cka[i] - cka[j])

    out = {"split": args.split, "n_images": len(imgs),
           "families": list(tc.FAMILIES),
           "fourier_similarity": sim_f.tolist(),
           "cka_to_clean": cka.tolist(),
           "cka_similarity": sim_c.tolist(),
           "combined": ((sim_f + sim_c) / 2.0).tolist()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[similarity] wrote {args.out}")


if __name__ == "__main__":
    main()
