#!/usr/bin/env python3
"""gate_b_lite.py — fit the delta_rgb probe bank (real path, P2/P5 end state).

Inputs: frozen E00 backbone-anchor features of the degraded IR x~.
Targets: delta_rgb per backbone level from BackboneFusedTeacher(E30-deg) on
(x~, z) with a NoCross second pass.  Ridge per level, out-of-fold R2 by stem
fold.  Saves `results/probe/delta_rgb_e30deg.pt` (CMP-full rho source) and the
report JSON.  `--synthetic N` keeps the CPU smoke.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(REPO / "experiments/12_degraded_ir_distill/src"))


def _fit_predict(Xtr, Ytr, Xte, lam=1.0):
    mx, my = Xtr.mean(0), Ytr.mean(0)
    Xc, Yc = Xtr - mx, Ytr - my
    A = Xc.T @ Xc + lam * np.eye(Xc.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    return (Xte - mx) @ W + my, W, mx, my


def _r2(y, p):
    ss = float(((y - y.mean(0)) ** 2).sum())
    return float(1.0 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def _collect(limit: int, teacher_ckpt: str, device: str):
    import cv2
    import torch
    import privkd  # noqa: F401  (adds exp09/10/11/12 src to sys.path)
    from dirkd import tcorrupt_shim as tc
    from dirkd.teachers import build_teacher
    from irkd.teacher_hooks import student_anchor_indices
    from privkd.survivor import paired_io
    from privkd.teachers import BackboneFusedTeacher

    root = paired_io.dv_root()
    stems = sorted(p.name[:-4] for p in (root / "ir/images/train").glob("*.jpg"))[:limit]
    e00 = build_teacher("clean_ir", str(REPO / "experiments/12_degraded_ir_distill/refs/e00_ir/weights/best.pt"),
                        device=device)
    e00.model.eval()
    anchors = student_anchor_indices(e00.model)
    feats: dict[int, torch.Tensor] = {}
    handles = []
    for i in anchors:
        def _mk(idx):
            def _h(mod, inp, out):
                feats[idx] = out.detach()
            return _h
        handles.append(e00.model.model[i].register_forward_hook(_mk(i)))
    fused = BackboneFusedTeacher(teacher_ckpt, device=device)

    X, Y, folds, names = [], [], [], []
    with torch.no_grad():
        for stem in stems:
            ir_path = root / "ir/images/train" / f"{stem}.jpg"
            rgb_path = root / "rgb/images/train" / f"{stem}.jpg"
            ir = cv2.cvtColor(cv2.imread(str(ir_path)), cv2.COLOR_BGR2RGB)
            rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
            rng = np.random.default_rng(tc.seed_for(999, "probe", stem, 0))
            spec = tc.sample_train_spec(rng, tc.SEEN, p_clean=0.0, max_chain=1)
            deg = tc.apply_chain(ir[..., 0], spec, tc.seed_for(999, "probe_op", stem, 0))
            if getattr(deg, "ndim", 0) == 3:
                deg = deg[..., 0]
            deg3 = np.stack([deg] * 3, axis=-1)
            li, _, _ = paired_io.letterbox_sq(deg3)
            lr, _, _ = paired_io.letterbox_sq(rgb)
            xt = torch.from_numpy(li.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
            x6 = torch.cat([xt, torch.from_numpy(lr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)], dim=1)
            feats.clear()
            e00.model(xt)
            xrow = [feats[i].float().mean(dim=(0, 2, 3)).cpu().numpy() for i in anchors]
            out = fused(x6, want_rgb=True)
            yrow = [d.float().mean(dim=(0, 2, 3)).cpu().numpy() if d is not None
                    else np.zeros(xrow[k].shape[0]) for k, d in enumerate(out.get("delta_rgb") or [])]
            if len(yrow) != len(xrow):
                continue
            X.append(xrow); Y.append(yrow)
            folds.append(int(tc.seed_for(7, "fold", stem) % 5)); names.append(stem)
    for h in handles:
        h.remove()
    return X, Y, np.array(folds), names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--synthetic", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        rec = {"id": "gate_b_lite", "synthetic": True, "r2": {"P3": None, "P4": None, "P5": None}}
        out.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"SYNTHETIC gate_b_lite -> {out}")
        return 0
    teacher = args.teacher or str(EXP / "runs/teachers/e30deg_s0_e40/weights/best.pt")
    if not Path(teacher).exists():
        print(f"BLOCKED: E30-deg checkpoint missing: {teacher}", file=sys.stderr)
        return 4
    X, Y, folds, names = _collect(args.limit, teacher, args.device)
    if len(X) < 4:
        print(f"BLOCKED: only {len(X)} usable images", file=sys.stderr)
        return 4
    import torch
    bank, r2 = {}, {}
    for lv in range(len(X[0])):
        Xa = np.stack([x[lv] for x in X]); Ya = np.stack([y[lv] for y in Y])
        pred = np.zeros_like(Ya)
        for f in range(5):
            tr, te = folds != f, folds == f
            if te.sum() == 0 or tr.sum() < 3:
                continue
            pred[te], _, _, _ = _fit_predict(Xa[tr], Ya[tr], Xa[te])
        r2[f"P{lv + 3}"] = _r2(Ya, pred)
        _, W, mx, my = _fit_predict(Xa, Ya, Xa)
        # heteroscedastic rho head: per-image log mean-squared-residual ridge on X
        resid = Ya - ((Xa - mx) @ W + my)
        logvar_t = np.log(np.mean(resid ** 2, axis=1) + 1e-9).reshape(-1, 1)
        _, Wr, mxr, myr = _fit_predict(Xa, logvar_t, Xa)
        bank[f"P{lv + 3}"] = {"W": W, "b": my - mx @ W, "in_dim": int(Xa.shape[1]),
                              "rho_W": Wr.reshape(-1), "rho_b": float((myr - mxr @ Wr).reshape(-1)[0]),
                              "rho_median_logvar": float(np.median(logvar_t))}
    probe = EXP / "results/probe/delta_rgb_e30deg.pt"
    probe.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"bank": bank, "meta": {"teacher": teacher, "n": len(X), "r2": r2}}, probe)
    rec = {"id": "gate_b_lite", "teacher": teacher, "n_images": len(X),
           "r2": {k: (float(v) if np.isfinite(v) else None) for k, v in r2.items()},
           "probe_bank": str(probe)}
    out.write_text(json.dumps(rec, indent=1) + "\n")
    if args.limit >= 1000:  # full run only: cmpfull/convproxy gate on this marker
        mk = EXP / "logs/gate_b_lite_done"
        mk.parent.mkdir(parents=True, exist_ok=True)
        mk.write_text(str(probe) + "\n")
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
