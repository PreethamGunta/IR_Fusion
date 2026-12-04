"""Benchmark metrics: mPC decomposition, silent-failure recall, day/night.

All AP numbers come from ``eval.coco_eval.evaluate`` (pycocotools, conf 0.001,
maxDet 100).  Nothing here re-implements AP.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from tcorrupt import FAMILIES, HELDOUT, PARAMS, SEEN, SEVERITIES, STAGES, BOX_AWARE

EXP = Path(__file__).resolve().parents[2]


def conditions_for(protocol: str) -> list[str]:
    """Condition ids for a multi-condition protocol."""
    if protocol == "clean":
        return ["clean"]
    if protocol == "full":
        return [f"fam:{f}:sev:{s}" for f in FAMILIES for s in SEVERITIES]
    if protocol == "sev135":
        return [f"fam:{f}:sev:{s}" for f in FAMILIES for s in (1, 3, 5)]
    if protocol == "mixed_seen_val":
        return ["mixed_seen_val"]
    if protocol == "chain_all":
        out = []
        for cid in PARAMS.get("chains", {}):
            out.append(f"chain:{cid}")
            out.extend(f"chain:{cid}:sev:{k}" for k in SEVERITIES)
        return out
    if protocol == "dvc":
        raise ValueError("dvc conditions are supplied by the external manifest")
    raise ValueError(f"unknown protocol {protocol!r}")


def parse_condition(cond: str):
    """Return (family, severity) for grid conditions, else None."""
    if cond.startswith("fam:"):
        p = cond.split(":")
        return p[1], int(p[3])
    return None


def _family_means(per_condition: dict) -> dict[str, float]:
    out = {}
    for f in FAMILIES:
        vals = []
        for s in SEVERITIES:
            rec = per_condition.get(f, {}).get(str(s))
            if rec is not None:
                vals.append(float(rec["AP"]))
        if vals:
            out[f] = float(np.mean(vals))
    return out


def _mean_over(per_condition: dict, families, severities=SEVERITIES) -> float:
    vals = []
    for f in families:
        for s in severities:
            rec = per_condition.get(f, {}).get(str(s))
            if rec is not None:
                vals.append(float(rec["AP"]))
    return float(np.mean(vals)) if vals else float("nan")


def aggregate(per_condition: dict, clean_ap: float) -> dict:
    """mPC and its registered decompositions."""
    family_means = _family_means(per_condition)
    all_vals = [v for f in family_means for v in
                [per_condition[f][str(s)]["AP"] for s in SEVERITIES
                 if str(s) in per_condition[f]]]
    mPC = float(np.mean(all_vals)) if all_vals else float("nan")
    m13 = _mean_over(per_condition, FAMILIES, (1, 2, 3))
    m45 = _mean_over(per_condition, FAMILIES, (4, 5))
    seen = _mean_over(per_condition, SEEN)
    held = _mean_over(per_condition, HELDOUT)
    held45 = _mean_over(per_condition, HELDOUT, (4, 5))
    held_primary = _mean_over(per_condition, [f for f in HELDOUT if f not in BOX_AWARE])
    held45_primary = _mean_over(per_condition,
                                [f for f in HELDOUT if f not in BOX_AWARE], (4, 5))
    worst = None
    if family_means:
        wf = min(family_means, key=family_means.get)
        worst = {"name": wf, "AP": family_means[wf]}
    loso = {}
    for stage, fams in _stage_families().items():
        vals = [family_means[f] for f in fams if f in family_means]
        if vals:
            loso[stage] = float(np.mean(vals))
    s2 = per_condition.get("S2_crossover", {})
    s2_vals = [s2[str(s)]["AP"] for s in SEVERITIES if str(s) in s2]
    return {
        "mPC": mPC,
        "mPC_L13": m13,
        "mPC_L45": m45,
        "rPC": float(mPC / clean_ap) if clean_ap and clean_ap > 0 else float("nan"),
        "mPC_seen": seen,
        "mPC_heldout": held,
        "mPC_heldout_L45": held45,
        # A5: S2 is a stress row, not part of the primary held-out metric.
        "mPC_heldout_primary_excl_S2": held_primary,
        "mPC_heldout_L45_primary_excl_S2": held45_primary,
        "S2_stress_row": {"AP": float(np.mean(s2_vals)) if s2_vals else None,
                          "per_severity": {str(s): s2[str(s)]["AP"]
                                           for s in SEVERITIES if str(s) in s2}},
        "worst_family": worst,
        "loso": loso,
        "family_mean_AP": family_means,
    }


def _stage_families() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in FAMILIES:
        out.setdefault(STAGES[f], []).append(f)
    return out


# ---------------------------------------------------------------------------
# silent-failure recall at the clean-optimal threshold
# ---------------------------------------------------------------------------

def _xywh_to_xyxy(b):
    x, y, w, h = b
    return np.array([x, y, x + w, y + h], dtype=np.float64)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def match_once(gt: dict, preds: list[dict], iou_thr: float = 0.5) -> dict:
    """Greedy per-image/class matching at conf 0.001.

    Returns per-detection TP flags and scores, plus the GT count.  Because the
    greedy order is descending score, raising the score threshold only drops
    the tail, so the flags are valid for every threshold.
    """
    gts: dict[tuple[int, int], list[np.ndarray]] = {}
    n_gt = 0
    for a in gt["annotations"]:
        if a.get("iscrowd", 0):
            continue
        key = (int(a["image_id"]), int(a["category_id"]))
        gts.setdefault(key, []).append(_xywh_to_xyxy(a["bbox"]))
        n_gt += 1
    by_key: dict[tuple[int, int], list[dict]] = {}
    for p in preds:
        if float(p.get("score", 0.0)) < 0.001:
            continue
        by_key.setdefault((int(p["image_id"]), int(p["category_id"])), []).append(p)
    scores, tp = [], []
    for key, dets in by_key.items():
        dets = sorted(dets, key=lambda d: -float(d["score"]))
        used = [False] * len(gts.get(key, []))
        for d in dets:
            box = _xywh_to_xyxy(d["bbox"])
            best, best_i = iou_thr, -1
            for i, g in enumerate(gts.get(key, [])):
                if used[i]:
                    continue
                v = _iou(box, g)
                if v >= best:
                    best, best_i = v, i
            hit = best_i >= 0
            if hit:
                used[best_i] = True
            scores.append(float(d["score"]))
            tp.append(hit)
    return {"scores": np.asarray(scores, dtype=np.float64),
            "tp": np.asarray(tp, dtype=bool), "n_gt": n_gt}


def best_f1_threshold(match: dict) -> tuple[float, float]:
    """Score threshold maximising F1; returns (threshold, best_F1)."""
    s, tp = match["scores"], match["tp"]
    n_gt = match["n_gt"]
    if s.size == 0 or n_gt == 0:
        return 0.0, 0.0
    order = np.argsort(-s, kind="mergesort")
    s, tp = s[order], tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    f1 = 2.0 * ctp / np.maximum(2.0 * ctp + cfp + (n_gt - ctp), 1e-9)
    i = int(np.argmax(f1))
    thr = float(s[i]) - 1e-9
    return thr, float(f1[i])


def recall_at(match: dict, thr: float) -> float:
    n_gt = match["n_gt"]
    if n_gt <= 0:
        return 0.0
    return float(np.sum(match["tp"] & (match["scores"] >= thr)) / n_gt)


# ---------------------------------------------------------------------------
# day/night split (luminance-based, same rule as the 09 oracle analysis)
# ---------------------------------------------------------------------------

def luminance_threshold() -> float:
    oracle = EXP.parents[1] / "experiments" / "09_graph_fusion" / "results" / "oracle_dv_val.json"
    if oracle.exists():
        try:
            d = json.loads(oracle.read_text())
            return float(d["thresholds"]["day_night_luminance_thr"])
        except Exception:
            pass
    return 77.5


def day_night_ids(dataset_root: Path, split: str, rgb: bool = True) -> dict[str, set[int]]:
    """Image ids split by the RGB mean luminance (cached on disk)."""
    root = Path(dataset_root)
    cache = EXP / "results" / f"day_night_{split}.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return {"day": set(d["day"]), "night": set(d["night"]),
                "threshold": d["threshold"]}
    mod = "rgb" if rgb else "ir"
    imgs = sorted((root / mod / "images" / split).glob("*.jpg"))
    if not imgs:
        imgs = sorted((root / "ir" / "images" / split).glob("*.jpg"))
    thr = luminance_threshold()
    day, night = [], []
    for i, p in enumerate(imgs):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        (day if float(g.mean()) >= thr else night).append(i)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"threshold": thr, "day": day, "night": night}))
    return {"day": set(day), "night": set(night), "threshold": thr}


def subset_gt(gt: dict, ids: set[int]) -> dict:
    return {"images": [i for i in gt["images"] if i["id"] in ids],
            "annotations": [a for a in gt["annotations"] if a["image_id"] in ids],
            "categories": gt["categories"]}
