"""Synthetic images/GT for CPU smoke tests (never touches DV data)."""
from __future__ import annotations

import numpy as np

from . import paths  # noqa: F401  (puts EXP11/src on sys.path)
import tcorrupt as tc

from . import dprime


def make_images(n, seed=1234, H=256, W=320):
    rng = np.random.default_rng(int(seed))
    out = []
    for i in range(int(n)):
        img = rng.normal(80, 4, (H, W))
        img = img + 30 * np.linspace(0, 1, H)[:, None]
        items = []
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
            items.append([k, 1, cx - hw, cy - hw, cx + hw, cy + hw])
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        out.append((img, items))
    return out


def gt_json(images) -> dict:
    imgs, anns = [], []
    ann_id = 0
    for i, (img, items) in enumerate(images):
        imgs.append({"id": i, "file_name": f"synth{i:04d}.jpg",
                     "width": int(img.shape[1]), "height": int(img.shape[0])})
        for it in items:
            x1, y1, x2, y2 = it[2:6]
            anns.append({"id": ann_id, "image_id": i, "category_id": int(it[1]),
                         "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         "area": float((x2 - x1) * (y2 - y1)), "iscrowd": 0,
                         "segmentation": []})
            ann_id += 1
    return {"images": imgs, "annotations": anns,
            "categories": [{"id": c, "name": str(c)} for c in range(1, 6)]}


def corrupt(img, fam, sev, seed):
    return tc.corrupt(img, fam, int(sev), int(seed))


def expand_conditions(spec: str, seeds=None) -> list[str]:
    """"clean,SEEN:1-5" -> clean + fam:<F>:sev:<s> for every SEEN family."""
    out = []
    for part in str(spec).split(","):
        p = part.strip()
        if not p:
            continue
        if p == "clean":
            out.append("clean")
        elif p.startswith("SEEN:"):
            rng = p.split(":", 1)[1]
            if "-" in rng:
                a, b = rng.split("-")
                sevs = range(int(a), int(b) + 1)
            else:
                sevs = [int(rng)]
            for f in tc.SEEN:
                for s in sevs:
                    out.append(f"fam:{f}:sev:{s}")
        elif p.startswith("HELDOUT:"):
            rng = p.split(":", 1)[1]
            a, b = (rng.split("-") + [rng])[:2] if "-" in rng else (rng, rng)
            for f in tc.HELDOUT:
                if f == "S2_crossover":
                    continue
                for s in range(int(a), int(b) + 1):
                    out.append(f"fam:{f}:sev:{s}")
        else:
            out.append(p)
    return out


def object_rows(img, items, cond_seed=None):
    """d' rows for every synthetic object in one image."""
    rows = []
    for it in items:
        box = tuple(it[2:6])
        others = [tuple(o[2:6]) for o in items if o[0] != it[0]]
        d = dprime.dprime_obs(img, box, others)
        df, sc = dprime.dprime_fast(img, box, others)
        rows.append({"gt_id": int(it[0]), "box": box,
                     "d_obs_pw": d["d_pw"], "d_obs_npw": d["d_npw"],
                     "d_fast": df, "signed_contrast": d["signed_contrast"],
                     "size": d["size"]})
    return rows
