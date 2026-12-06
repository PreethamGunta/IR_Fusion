"""Per-object attributes from the DV ground truth (X02)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import paths


def _gt(split):
    return json.loads(paths.gt_path(split).read_text())


def _day_ids(split):
    from tbench.metrics import day_night_ids

    try:
        return day_night_ids(paths.dv_root(), split)["day"]
    except Exception:
        return set()


def build_attrs(split: str) -> list[dict]:
    gt = _gt(split)
    img_meta = {int(i["id"]): i for i in gt["images"]}
    day = _day_ids(split)
    per_img: dict[int, list[dict]] = {}
    for a in gt["annotations"]:
        x, y, w, h = (float(v) for v in a["bbox"])
        per_img.setdefault(int(a["image_id"]), []).append({
            "image_id": int(a["image_id"]), "gt_id": int(a["id"]),
            "cls": int(a["category_id"]),
            "x1": x, "y1": y, "x2": x + w, "y2": y + h,
            "w": w, "h": h, "size": float(math.sqrt(max(w * h, 1e-9))),
            "aspect": float(w / h) if h > 0 else 0.0,
        })
    out: list[dict] = []
    for image_id, objs in per_img.items():
        meta = img_meta.get(image_id, {})
        W = float(meta.get("width", 640))
        H = float(meta.get("height", 512))
        centres = [((o["x1"] + o["x2"]) / 2, (o["y1"] + o["y2"]) / 2, o) for o in objs]
        for o in objs:
            cx, cy = (o["x1"] + o["x2"]) / 2, (o["y1"] + o["y2"]) / 2
            n_neigh = 0
            row_ctx = 0
            long_len = max(o["w"], o["h"])
            ux, uy = (1.0, 0.0) if o["w"] >= o["h"] else (0.0, 1.0)
            for ox, oy, p in centres:
                if p is o:
                    continue
                dx, dy = ox - cx, oy - cy
                if math.hypot(dx, dy) <= 1.5 * max(o["w"], o["h"]):
                    n_neigh += 1
                if p["cls"] != o["cls"]:
                    continue
                proj = abs(dx * ux + dy * uy)
                perp = abs(dx * uy - dy * ux)
                if proj <= 2.5 * long_len and proj > 0:
                    theta = math.degrees(math.atan2(perp, proj))
                    if theta <= 20.0:
                        row_ctx += 1
            o = dict(o)
            o["n_neighbors"] = int(n_neigh)
            o["dense"] = int(n_neigh >= 2)
            o["row_context"] = int(row_ctx >= 2)
            o["day"] = int(image_id in day)
            o["edge"] = int(o["x1"] <= 4 or o["y1"] <= 4 or
                            W - o["x2"] <= 4 or H - o["y2"] <= 4)
            out.append(o)
    out.sort(key=lambda r: (r["image_id"], r["gt_id"]))
    return out
