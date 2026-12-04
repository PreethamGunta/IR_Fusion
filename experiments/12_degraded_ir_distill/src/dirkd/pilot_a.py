"""Pilot A: how much of E14's clean gain is the RGB residual?

Pre-registered procedure (PREREG_method_v1.md, Pilot A):

1. Extract ``T_ir`` and ``Delta`` at P3/P4/P5 from E14 with ``irkd.E30Teacher``.
2. Train ``g: T_ir -> Delta`` (three 3x3 convs per level, MSE), online on train.
3. Report the explained variance of ``Delta`` on val, split by luminance
   day/night and by fg/bg.
4. Run the teacher's neck+head on (a) ``T_ir + Delta``, (b) ``T_ir + 0``,
   (c) ``T_ir + g(T_ir)`` by overriding the fuse output with a forward hook;
   report val AP (pycocotools) for each.
5. ``phi = [AP(c) - AP(b)] / [AP(a) - AP(b)]`` and
   ``m = AP(c) - 0.58757``.

Decision: ``phi < 0.25`` or ``m < +0.5 pp`` -> RGB-privileged KD into an
IR-only student is dead (kept as a diagnostic).  ``phi > 0.5`` and
``m >= +1.0 pp`` -> alive.  Anything between counts as dead for the headline.

This module is GPU work; run it through ``queue_runner``/``sbatch``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import E00_VAL_RECT, EXP, REPO, tcorrupt_shim as tc
from .gfdata_shim import make_dataset_v2

sys.path.insert(0, str(REPO / "experiments" / "09_graph_fusion" / "src"))


class DeltaNet(nn.Module):
    """Three 3x3 convs (C->C, GELU) mapping T_ir to Delta at one level."""

    def __init__(self, c: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return self.net(x.float())


def _cfg(imgsz: int = 640, workers: int = 8):
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    cfg = get_cfg(DEFAULT_CFG)
    cfg.imgsz = imgsz
    cfg.rect = False
    cfg.task = "detect"
    cfg.fraction = 1.0
    cfg.cache = False
    cfg.workers = workers
    return cfg


def pair_loader(data, rgb_data, split, batch, workers, imgsz=640):
    from torch.utils.data import DataLoader
    from ultralytics.data.dataset import YOLODataset

    cfg = _cfg(imgsz, workers)
    ds = make_dataset_v2(cfg, data[split], batch, data, mode="val", rect=False,
                         stride=32, modality="pair", rgb_data=rgb_data,
                         rgb_img_path=rgb_data[split])
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                      collate_fn=YOLODataset.collate_fn, pin_memory=True)


def _capture(teacher, img):
    """One teacher forward returning (ir, delta, fused, raw head)."""
    det = teacher.model.model[-1]
    feats: dict[int, torch.Tensor] = {}
    head: dict[str, torch.Tensor] = {}

    def mk(i):
        def hook(_m, _inp, out):
            feats[i] = out
        return hook

    def hhook(_m, _inp, out):
        head.update(out[1] if isinstance(out, tuple) else out)

    hs = [teacher.model.model[i].register_forward_hook(mk(i))
          for i in teacher.anchor_idx]
    hs.append(det.register_forward_hook(hhook))
    try:
        teacher.model._predict_once(img)
    finally:
        for h in hs:
            h.remove()
    ir = [feats[i].float() for i in teacher.anchor_idx]
    delta = [m.last_delta.float() for m in teacher.fuse_modules]
    fused = [a + d for a, d in zip(ir, delta)]
    return ir, delta, fused, head


def _override_forward(teacher, modifier, img):
    """Forward with the fuse outputs replaced by ``ir + modifier(ir)``."""
    feats: dict[int, torch.Tensor] = {}
    head: dict[str, torch.Tensor] = {}
    det = teacher.model.model[-1]

    def mk(i):
        def hook(_m, _inp, out):
            feats[i] = out
        return hook

    hooks = [teacher.model.model[i].register_forward_hook(mk(i))
             for i in teacher.anchor_idx]

    def fhook(_m, _inp, out, lvl):
        ir = feats[teacher.anchor_idx[lvl]]
        return ir + modifier[lvl](ir)

    for lvl, m in enumerate(teacher.fuse_modules):
        hooks.append(m.register_forward_hook(
            lambda _m, _i, out, lvl=lvl: fhook(_m, _i, out, lvl)))

    def hhook(_m, _inp, out):
        head.update(out[1] if isinstance(out, tuple) else out)

    hooks.append(det.register_forward_hook(hhook))
    try:
        teacher.model._predict_once(img)
    finally:
        for h in hooks:
            h.remove()
    return head


def _export(dets, ids, ori_shapes, in_shape) -> list[dict]:
    from ultralytics.utils.ops import scale_boxes

    preds = []
    for i, res in zip(ids, dets):
        if res is None or not len(res):
            continue
        boxes = scale_boxes(in_shape, res[:, :4], ori_shapes[i]).cpu().numpy()
        cls = res[:, 5].cpu().numpy().astype(int)
        conf = res[:, 4].cpu().numpy()
        for (x1, y1, x2, y2), c, s in zip(boxes, cls, conf):
            preds.append({"image_id": int(i), "category_id": int(c) + 1,
                          "bbox": [round(float(x1), 2), round(float(y1), 2),
                                   round(float(x2 - x1), 2),
                                   round(float(y2 - y1), 2)],
                          "score": round(float(s), 6)})
    return preds


@torch.no_grad()
def evaluate_variant(teacher, g, loader, gt, root, variant: str, device) -> dict:
    from eval.coco_eval import evaluate
    from tbench.metrics import day_night_ids, subset_gt
    from .teachers import decode_head

    all_preds = []
    offset = 0
    for batch in loader:
        img = batch["img"].to(device).float() / 255.0
        if variant == "b":
            mods = [lambda x: torch.zeros_like(x) for _ in range(3)]
            head = _override_forward(teacher, mods, img)
        elif variant == "c":
            mods = [g[l] for l in range(3)]
            head = _override_forward(teacher, mods, img)
        else:  # "a": teacher as-is
            _ir, _d, _f, head = _capture(teacher, img)
        dets = decode_head(teacher.model, head, conf=0.001, iou=0.6, max_det=100)
        ori = [tuple(s) if not torch.is_tensor(s) else tuple(s.tolist())
               for s in batch["ori_shape"]]
        ids = list(range(offset, offset + img.shape[0]))
        offset += img.shape[0]
        all_preds.extend(_export(dets, ids, ori, tuple(img.shape[2:])))
    rec = evaluate(gt, all_preds, conf=0.001, max_det=100)
    dn = day_night_ids(Path(root), "val")
    out = {"AP": rec["AP"], "AP50": rec["AP50"]}
    for key, ids in (("day", dn["day"]), ("night", dn["night"])):
        sub = [p for p in all_preds if p["image_id"] in ids]
        out[key] = evaluate(subset_gt(gt, ids), sub, conf=0.001, max_det=100)["AP"]
    return out


@torch.no_grad()
def explained_variance(teacher, g, loader, root, device) -> dict:
    from tbench.metrics import day_night_ids

    dn = day_night_ids(Path(root), "val")
    sums = {l: {"sse": 0.0, "sst": 0.0, "n": 0,
                "sse_fg": 0.0, "sst_fg": 0.0, "n_fg": 0,
                "sse_bg": 0.0, "sst_bg": 0.0, "n_bg": 0,
                "sse_day": 0.0, "sst_day": 0.0, "n_day": 0,
                "sse_night": 0.0, "sst_night": 0.0, "n_night": 0}
            for l in range(3)}
    offset = 0
    for batch in loader:
        img = batch["img"].to(device).float() / 255.0
        ir, delta, _fused, _head = _capture(teacher, img)
        boxes = batch["bboxes"]
        idx = batch["batch_idx"]
        for l in range(3):
            pred = g[l](ir[l])
            tgt = delta[l]
            h, w = tgt.shape[-2:]
            mask = torch.zeros(img.shape[0], 1, h, w, device=device)
            for bi, box in zip(idx.tolist(), boxes.tolist()):
                bi = int(bi)
                x, y, bw, bh = box
                x1, y1 = int(max(0, (x - bw / 2) * w)), int(max(0, (y - bh / 2) * h))
                x2, y2 = int(min(w, (x + bw / 2) * w)), int(min(h, (y + bh / 2) * h))
                if x2 > x1 and y2 > y1:
                    mask[bi, 0, y1:y2, x1:x2] = 1.0
            err = (pred - tgt) ** 2
            sst = (tgt - tgt.mean(dim=(0, 2, 3), keepdim=True)) ** 2
            d = sums[l]
            d["sse"] += float(err.sum())
            d["sst"] += float(sst.sum())
            d["n"] += int(err.numel())
            for tag, m in (("fg", mask), ("bg", 1 - mask)):
                d[f"sse_{tag}"] += float((err * m).sum())
                d[f"sst_{tag}"] += float((sst * m).sum())
                d[f"n_{tag}"] += int(m.sum())
        bs = img.shape[0]
        for bi in range(bs):
            key = "day" if (offset + bi) in dn["day"] else "night"
            for l in range(3):
                pred = g[l](ir[l][bi:bi + 1])
                tgt = delta[l][bi:bi + 1]
                d = sums[l]
                d[f"sse_{key}"] += float(((pred - tgt) ** 2).sum())
                d[f"sst_{key}"] += float(((tgt - tgt.mean()) ** 2).sum())
                d[f"n_{key}"] += int(tgt.numel())
        offset += bs

    def ev(d, tag):
        sst = d[f"sst_{tag}"] if tag else d["sst"]
        sse = d[f"sse_{tag}"] if tag else d["sse"]
        return float(1.0 - sse / sst) if sst > 0 else float("nan")

    return {
        f"P{3 + l}": {"EV": ev(sums[l], ""), "fg": ev(sums[l], "fg"),
                      "bg": ev(sums[l], "bg"), "day": ev(sums[l], "day"),
                      "night": ev(sums[l], "night")}
        for l in range(3)
    }


def train_g(teacher, g, loader, device, epochs: int, lr: float) -> list[float]:
    opts = [torch.optim.Adam(m.parameters(), lr=lr) for m in g]
    hist = []
    for ep in range(epochs):
        tot, n = 0.0, 0
        for batch in loader:
            img = batch["img"].to(device).float() / 255.0
            ir, delta, _f, _h = _capture(teacher, img)
            loss = sum(F.mse_loss(g[l](ir[l]), delta[l]) for l in range(3)) / 3.0
            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            for o in opts:
                o.step()
            tot += float(loss.detach())
            n += 1
        hist.append(tot / max(n, 1))
        print(f"[pilotA] g epoch {ep + 1}/{epochs} mse={hist[-1]:.6f}", flush=True)
    return hist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--data", required=True, help="IR yaml")
    ap.add_argument("--rgb-yaml", required=True)
    ap.add_argument("--gt", required=True, help="COCO GT dv_v2_ir_val.json")
    ap.add_argument("--out", default="results/pilot_A.json")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--g-epochs", type=int, default=1)
    ap.add_argument("--g-lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from ultralytics.data.utils import check_det_dataset
    from irkd.teacher_hooks import E30Teacher

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = check_det_dataset(args.data)
    rgb_data = check_det_dataset(args.rgb_yaml)
    train_loader = pair_loader(data, rgb_data, "train", args.batch, args.workers)
    val_loader = pair_loader(data, rgb_data, "val", args.batch, args.workers)
    if args.limit:
        from torch.utils.data import Subset
        train_loader = torch.utils.data.DataLoader(
            Subset(train_loader.dataset, list(range(args.limit))),
            batch_size=args.batch, shuffle=False,
            collate_fn=train_loader.collate_fn)
        val_loader = torch.utils.data.DataLoader(
            Subset(val_loader.dataset, list(range(min(args.limit, 200)))),
            batch_size=args.batch, shuffle=False,
            collate_fn=val_loader.collate_fn)

    teacher = E30Teacher(args.teacher_ckpt, device=device)
    channels = teacher.channels
    g = [DeltaNet(c).to(device) for c in channels]
    root = str(Path(data["path"]).parent)  # DV_ROOT (contains ir/ and rgb/)
    hist = train_g(teacher, g, train_loader, device, args.g_epochs, args.g_lr)
    ev = explained_variance(teacher, g, val_loader, root, device)

    gt = json.loads(Path(args.gt).read_text())
    aps = {v: evaluate_variant(teacher, g, val_loader, gt, root, v, device)
           for v in ("a", "b", "c")}
    ap_a, ap_b, ap_c = aps["a"]["AP"], aps["b"]["AP"], aps["c"]["AP"]
    denom = ap_a - ap_b
    phi = (ap_c - ap_b) / denom if abs(denom) > 1e-9 else float("nan")
    margin = ap_c - E00_VAL_RECT
    if not (phi == phi) or phi < 0.25 or margin < 0.005:
        decision = "DEAD"
    elif phi > 0.5 and margin >= 0.010:
        decision = "ALIVE"
    else:
        decision = "DEAD_FOR_HEADLINE"
    out = {
        "teacher_ckpt": str(args.teacher_ckpt),
        "channels": channels, "g_epochs": args.g_epochs, "g_mse": hist,
        "explained_variance": ev, "val_AP": aps,
        "phi": phi, "margin_over_E00": margin,
        "decision": decision,
        "params_sha": tc.PARAMS_SHA, "tcorrupt": tc.describe(),
    }
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[pilotA] AP a={ap_a:.4f} b={ap_b:.4f} c={ap_c:.4f} "
          f"phi={phi:.3f} m={margin:+.4f} -> {decision}")
    print(f"[pilotA] wrote {p}")


if __name__ == "__main__":
    main()
