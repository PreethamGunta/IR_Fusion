#!/usr/bin/env python3
"""Pre-register sigma* for structured observer noise from predicted hit rates."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

from ebudget import dprime, h1law, imageio_dv, observer_noise, paths, stats, synth, table  # noqa: E402

FAMILIES = ("CS", "RS", "PF")


def _fit_psi(rows):
    if "d_npw_pred" in rows:
        raw = np.asarray(rows["d_npw_pred"], dtype=np.float64)
        ld = np.log10(np.maximum(raw, 1e-12))
    else:
        ld = np.asarray(rows["log10_obs_npw"], dtype=np.float64)
    y = np.asarray(rows["hit01"], dtype=np.float64)
    return stats.logistic_fit(ld[:, None], y)


def _read_w_rows(run):
    d = EXP / "results" / "X06" / run / "W"
    files = sorted(d.glob("*.csv.gz"))
    if not files:
        return None
    return table.concat_tables(files)


def _sigma_grid(rows):
    return sorted(set(float(v) for v in np.asarray(rows["sigma"])))


def _object_spectra(images, boxes, limit=None):
    """[(family-independent S2, Nclutter, L)] per object."""
    out = []
    for idx, img in images[:limit]:
        items = boxes.get(idx, [])
        for it in items:
            box = tuple(it[2:6])
            others = [tuple(o[2:6]) for o in items if o[0] != it[0]]
            sig = dprime._signal(img, box, others)
            L = sig["g"]["L"]
            Nclut, _ = dprime.noise_psd_patches(img, box, others, L)
            out.append((sig["S2"], Nclut, L))
    return out


def _evaluate_family(spectra, family, sigmas, beta):
    rows = []
    for sigma in sigmas:
        dpw, dnpw = [], []
        for S2, Nclut, L in spectra:
            N = Nclut + observer_noise.noise_psd(family, L, sigma)
            N[0, 0] = 0.0
            a, b = dprime.dprime_from_spectra(S2, N)
            dpw.append(a)
            dnpw.append(b)
        ldw = np.log10(np.maximum(dpw, 1e-12))[:, None]
        ldn = np.log10(np.maximum(dnpw, 1e-12))[:, None]
        pw = float(np.mean(stats.logistic_predict(ldw, beta)))
        pn = float(np.mean(stats.logistic_predict(ldn, beta)))
        rows.append({"sigma": float(sigma), "mean_pw": pw, "mean_npw": pn,
                     "diff": pw - pn})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e00fix_s0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-images", type=int, default=600)
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        print(f"SYNTHETIC sigma selection n={args.synthetic}")
        tbl = h1law.synthetic_table(20000, seed=5)
        beta = _fit_psi(tbl)
        simgs = synth.make_images(args.synthetic)
        images = [(i, img) for i, (img, _) in enumerate(simgs)]
        boxes = {i: items for i, (_, items) in enumerate(simgs)}
        spectra = _object_spectra(images, boxes)
        sigmas = [0.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0]
        rows = {}
        fams = {}
        for fam in FAMILIES:
            rr = _evaluate_family(spectra, fam, sigmas, beta)
            rows[fam] = rr
            ok = [r for r in rr if r["diff"] >= 0.15 and 0.2 <= r["mean_npw"] <= 0.8]
            if ok:
                best = max(ok, key=lambda r: r["diff"])
                fams[fam] = {"sigma_star": best["sigma"], "status": "ok",
                             **{k: best[k] for k in ("diff", "mean_pw", "mean_npw")}}
            else:
                fams[fam] = {"status": "dropped", "reason": "no admissible sigma"}
        rec = {"families": fams, "grid": sigmas, "rows": rows, "psi": beta.tolist(),
               "fitted_from": "synthetic", "utc": time.strftime(
                   "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "synthetic": True}
        out.write_text(json.dumps(rec, indent=1))
        print(json.dumps(fams, indent=1))
        return 0

    wrows = _read_w_rows(args.run)
    if wrows is None:
        print(f"BLOCKED: no W rows under results/X06/{args.run}/W")
        return 4
    beta = _fit_psi(wrows)
    sigmas = _sigma_grid(wrows)

    img_paths = imageio_dv.list_images("val")
    perm = np.random.default_rng(0).permutation(len(img_paths))
    ids = [int(i) for i in perm[:args.n_images]]
    boxes = imageio_dv.load_gt_boxes("val")
    images = [(i, cv2.imread(str(img_paths[i]), cv2.IMREAD_GRAYSCALE)) for i in ids]
    spectra = _object_spectra(images, boxes)

    fams, rows = {}, {}
    for fam in FAMILIES:
        rr = _evaluate_family(spectra, fam, sigmas, beta)
        rows[fam] = rr
        ok = [r for r in rr if r["diff"] >= 0.15 and 0.2 <= r["mean_npw"] <= 0.8]
        if ok:
            best = max(ok, key=lambda r: r["diff"])
            fams[fam] = {"sigma_star": best["sigma"], "status": "ok",
                         **{k: best[k] for k in ("diff", "mean_pw", "mean_npw")}}
        else:
            fams[fam] = {"status": "dropped", "reason": "no admissible sigma"}

    import tcorrupt as tc
    rec = {"families": fams, "grid": sigmas, "rows": rows, "psi": beta.tolist(),
           "fitted_from": args.run, "n_images": len(ids),
           "n_objects": len(spectra), "params_sha": tc.PARAMS_SHA,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.write_text(json.dumps(rec, indent=1))
    if out.resolve().parent == (EXP / "prereg").resolve():
        subprocess.run([sys.executable, str(EXP / "scripts" / "hash_artifact.py"),
                        str(out), "--label", "X06 sigma v1"], check=False)
    print(json.dumps(fams, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
