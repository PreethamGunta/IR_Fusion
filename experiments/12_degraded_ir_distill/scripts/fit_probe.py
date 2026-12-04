#!/usr/bin/env python3
"""Fit arm (e)'s out-of-fold Bayes projection ``E[T_l | Z]``.

Data: letterbox-only (no mosaic) train pairs, 3 passes.  For pass ``rep`` the
corruption spec of image ``stem`` is drawn from
``seed_for(999, "probe", stem, rep)`` over SEEN operators at all severities.
``g_k`` (fold ``k``) trains on images whose fold is ``!= k``; at inference the
student's fold selects ``g_k``.

The probe is fitted once, before any student training, and never refreshed.
``v_l`` (mean per-location variance of ``T_l`` over train) and the in-fold /
out-of-fold R^2 (the mosaic-leak diagnostic) are stored in the checkpoint.

    python scripts/fit_probe.py --teacher-kind clean_ir \
        --teacher-ckpt refs/e00_ir/weights/best.pt \
        --data configs/dv_ir.yaml --rgb-yaml configs/dv_rgb.yaml \
        --passes 3 --out results/probe/clean_ir.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

from dirkd import tcorrupt_shim as tc  # noqa: E402
from dirkd import paths  # noqa: E402
from dirkd.gfdata_shim import EXP09  # noqa: E402,F401
from dirkd.probe import (FOLD_SEED, N_FOLDS, LevelProbe, ProbeBank,  # noqa: E402
                         gaussian_nll, r2_score)
from dirkd.teachers import build_teacher  # noqa: E402
from dirkd.views import build_tri_view  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_loader(args, data, rgb_data):
    from torch.utils.data import DataLoader
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    from ultralytics.data.dataset import YOLODataset

    cfg = get_cfg(DEFAULT_CFG)
    cfg.imgsz = args.imgsz
    cfg.rect = False
    cfg.task = "detect"
    cfg.fraction = 1.0
    cfg.cache = False
    ds = build_tri_view(
        cfg, data["train"], args.batch, data, mode=args.views,
        rgb_data=rgb_data, rgb_img_path=rgb_data["train"], stride=32,
        seed=0, families=tc.SEEN, p_clean=0.0, corrupt=True, probe_mode=True)
    n = len(ds)
    if args.limit:
        codes = list(range(args.limit))
    else:
        codes = [rep * n + i for rep in range(args.passes) for i in range(n)]
    loader = DataLoader(ds, batch_size=args.batch, sampler=codes,
                        num_workers=args.workers,
                        collate_fn=YOLODataset.collate_fn, pin_memory=True)
    return loader, n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-kind", default="clean_ir",
                    choices=["clean_ir", "fused"])
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--rgb-yaml", default=None)
    ap.add_argument("--out", default="results/probe/probe.pt")
    ap.add_argument("--views", default=None, choices=["cc", "ccr"])
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--r2-images", type=int, default=256)
    args = ap.parse_args()

    from ultralytics.data.utils import check_det_dataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = check_det_dataset(args.data or str(paths.data_yaml("dv_ir")))
    rgb_data = check_det_dataset(args.rgb_yaml or str(paths.data_yaml("dv_rgb")))
    args.views = args.views or ("ccr" if args.teacher_kind == "fused" else "cc")

    loader, n = make_loader(args, data, rgb_data)
    teacher = build_teacher(args.teacher_kind, args.teacher_ckpt, device=device)
    ref = build_teacher("clean_ir", str(paths.ref_e00()), device=device)

    def teacher_view(batch):
        if args.teacher_kind == "fused":
            return batch["img"][:, 3:9].float() / 255.0
        return batch["img"][:, 3:6].float() / 255.0

    probes = [[LevelProbe(ref.channels[l], teacher.channels[l]).to(device)
               for l in range(3)] for _ in range(N_FOLDS)]
    opts = [torch.optim.Adam(
        [p for l in range(3) for p in probes[k][l].parameters()], lr=args.lr)
        for k in range(N_FOLDS)]

    s1 = [None, None, None]
    s2 = [None, None, None]
    n_var = 0
    t0 = time.time()
    seen = 0
    total = len(loader) * args.batch
    for batch in loader:
        student = batch["img"][:, :3].to(device).float() / 255.0
        clean = teacher_view(batch).to(device)
        folds = torch.tensor(list(batch["fold"]), dtype=torch.long, device=device)
        with torch.no_grad():
            r = [f.float() for f in ref(student)["feats"]]
            t = [f.float() for f in teacher(clean)["feats"]]
        if seen < n:  # first pass only: stream v_l from teacher features
            for l in range(3):
                if s1[l] is None:
                    s1[l] = torch.zeros_like(t[l][0])
                    s2[l] = torch.zeros_like(t[l][0] ** 2)
                s1[l] += t[l].sum(dim=0)
                s2[l] += (t[l] ** 2).sum(dim=0)
            n_var += t[0].shape[0]
        for k in range(N_FOLDS):
            sel = folds != k
            if not bool(sel.any()):
                continue
            loss = 0.0
            for l in range(3):
                mu, lv = probes[k][l](r[l][sel])
                loss = loss + gaussian_nll(mu, lv, t[l][sel])
            opts[k].zero_grad(set_to_none=True)
            (loss / 3.0).backward()
            opts[k].step()
        seen += student.shape[0]
        if seen % (args.batch * 100) == 0:
            print(f"[fit_probe] {seen}/{total} ({time.time() - t0:.0f}s)", flush=True)

    v_l = []
    for l in range(3):
        mean = s1[l] / max(n_var, 1)
        var = s2[l] / max(n_var, 1) - mean ** 2
        v_l.append(float(var.mean().clamp_min(0)))
    print(f"[fit_probe] v_l={v_l}", flush=True)

    # in-fold / out-of-fold R^2 on a fixed subset (mosaic-leak diagnostic)
    r2 = {f"P{3 + l}": {"in_fold": float("nan"), "out_of_fold": float("nan")}
          for l in range(3)}
    acc = {l: {"in_mu": [], "in_t": [], "out_mu": [], "out_t": []}
           for l in range(3)}
    budget = args.r2_images
    with torch.no_grad():
        for batch in loader:
            if budget <= 0:
                break
            student = batch["img"][:, :3].to(device).float() / 255.0
            clean = teacher_view(batch).to(device)
            folds = torch.tensor(list(batch["fold"]), dtype=torch.long, device=device)
            r = [f.float() for f in ref(student)["feats"]]
            t = [f.float() for f in teacher(clean)["feats"]]
            take = min(budget, student.shape[0])
            r = [x[:take] for x in r]
            t = [x[:take] for x in t]
            folds = folds[:take]
            for k in range(N_FOLDS):
                out = folds == k
                inn = ~out
                if not bool(out.any()):
                    continue
                for l in range(3):
                    mu, _ = probes[k][l](r[l][out])
                    acc[l]["out_mu"].append(mu.cpu())
                    acc[l]["out_t"].append(t[l][out].cpu())
                    if bool(inn.any()):
                        mu2, _ = probes[k][l](r[l][inn])
                        acc[l]["in_mu"].append(mu2.cpu())
                        acc[l]["in_t"].append(t[l][inn].cpu())
            budget -= take
    for l in range(3):
        d = acc[l]
        if d["in_mu"] and d["out_mu"]:
            r2[f"P{3 + l}"] = {
                "in_fold": r2_score(torch.cat(d["in_mu"]), torch.cat(d["in_t"])),
                "out_of_fold": r2_score(torch.cat(d["out_mu"]), torch.cat(d["out_t"])),
            }
    gaps = [v["in_fold"] - v["out_of_fold"] for v in r2.values()
            if v["in_fold"] == v["in_fold"] and v["out_of_fold"] == v["out_of_fold"]]
    leak = bool(gaps and max(gaps) > 0.05)

    bank = ProbeBank(ref.channels, teacher.channels, v_l=v_l, probes=probes,
                     meta={})
    bank.meta = {
        "teacher_kind": args.teacher_kind,
        "teacher_ckpt": str(args.teacher_ckpt),
        "teacher_sha256": sha256(Path(args.teacher_ckpt)),
        "ref_ckpt": str(paths.ref_e00()),
        "ref_sha256": sha256(paths.ref_e00()),
        "views": args.views, "passes": args.passes, "batch": args.batch,
        "r2": r2, "leak_flag": leak, "max_gap": max(gaps) if gaps else None,
        "params_sha": tc.PARAMS_SHA, "tcorrupt": tc.describe(),
        "fold_seed": FOLD_SEED, "fold_rule": "seed_for(7,'fold',stem)%5",
        "probe_seed": 999, "v_l": v_l,
        "wall_s": round(time.time() - t0, 1),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out)
    bank.save(out)
    out.with_suffix(".json").write_text(json.dumps(bank.meta, indent=1) + "\n")
    print(f"[fit_probe] wrote {out}; R2={json.dumps(r2)} leak={leak}")


if __name__ == "__main__":
    main()
