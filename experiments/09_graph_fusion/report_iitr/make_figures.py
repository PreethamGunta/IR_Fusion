#!/usr/bin/env python3
"""Assemble figures for the IITR report from available artifacts + schematics."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

EXP = Path("/home2/home/preetham_g/gate_ir_release/experiments/09_graph_fusion")
BUNDLE = Path("/home2/home/preetham_g/gate_ir_release/scratch/gate_ir_bundle_2026-11-27")
OUT = EXP / "report_iitr" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "savefig.bbox": "tight", "figure.dpi": 200})


def copy(src: Path, dst: str):
    if src.exists():
        shutil.copy2(src, OUT / dst)
        print("[copy]", dst, "<-", src.name)
    else:
        print("[MISS]", src)


def gt_boxes(image_id: int):
    gt = json.loads((EXP / "results/gt/dv_v2_ir_test.json").read_text())
    return [a["bbox"] for a in gt["annotations"] if a["image_id"] == image_id]


def draw_gt(src: Path, dst: str, image_id: int):
    img = cv2.imread(str(src))
    for x, y, w, h in gt_boxes(image_id):
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 180, 0), 1)
    cv2.imwrite(str(OUT / dst), img)
    print("[draw]", dst)


# ---------------------------------------------------------------- block diagram
def box(ax, x, y, w, h, text, fc="#e8f0fe", ec="#1a73e8", ls="-", fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p1, p2, ls="-", color="#333333"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=9,
                                 lw=1.1, color=color, ls=ls))


def yolo_diagram():
    fig, ax = plt.subplots(figsize=(8.0, 1.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.4); ax.axis("off")
    box(ax, 0.2, 0.55, 2.3, 1.2, "Backbone\n(YOLO12s)\n$P_3$ / $P_4$ / $P_5$")
    box(ax, 3.4, 0.55, 2.4, 1.2, "Neck\n(PAN-FPN)")
    box(ax, 6.8, 0.55, 2.0, 1.2, "Detection\nhead")
    box(ax, 9.1, 0.55, 0.8, 1.2, "boxes\n+ cls", fc="#f1f3f4", ec="#5f6368", fs=7)
    arrow(ax, (2.5, 1.15), (3.4, 1.15))
    arrow(ax, (5.8, 1.15), (6.8, 1.15))
    arrow(ax, (8.8, 1.15), (9.1, 1.15))
    ax.text(0.2, 2.1, "multi-scale features injected here", fontsize=7, color="#5f6368")
    fig.savefig(OUT / "yolo.png"); plt.close(fig)
    print("[fig] yolo.png")


def infranet_diagram():
    fig, ax = plt.subplots(figsize=(8.4, 2.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.2); ax.axis("off")
    # main IR path
    box(ax, 0.2, 1.85, 1.3, 0.8, "IR input")
    box(ax, 2.0, 1.85, 1.8, 0.8, "IR backbone")
    box(ax, 4.3, 1.85, 1.6, 0.8, "$P_3/P_4/P_5$")
    box(ax, 6.4, 1.85, 1.6, 0.8, "Neck")
    box(ax, 8.5, 1.85, 1.0, 0.8, "Head")
    for a, b in (((1.5, 2.25), (2.0, 2.25)), ((3.8, 2.25), (4.3, 2.25)),
                 ((5.9, 2.25), (6.4, 2.25)), ((8.0, 2.25), (8.5, 2.25))):
        arrow(ax, a, b)
    # auxiliary RGB path (training only)
    box(ax, 0.2, 0.45, 1.3, 0.8, "RGB input", fc="#fef7e0", ec="#f9ab00", ls="--")
    box(ax, 2.0, 0.45, 1.8, 0.8, "RGB stem", fc="#fef7e0", ec="#f9ab00", ls="--")
    box(ax, 4.3, 0.45, 1.6, 0.8, "QualGate\n$q\\in(0,1)$", fc="#fef7e0", ec="#f9ab00", ls="--")
    box(ax, 6.4, 0.45, 1.6, 0.8, "Aux head", fc="#fef7e0", ec="#f9ab00", ls="--")
    arrow(ax, (1.5, 0.85), (2.0, 0.85), ls="--", color="#b06000")
    arrow(ax, (3.8, 0.85), (4.3, 0.85), ls="--", color="#b06000")
    arrow(ax, (5.9, 0.85), (6.4, 0.85), ls="--", color="#b06000")
    # gate to the fusion points
    for x in (4.7, 5.4, 6.1):
        arrow(ax, (5.1, 1.25), (x, 1.85), ls="--", color="#b06000")
    ax.text(2.0, 0.05, "training-only branch (removed at test time)", fontsize=7,
            color="#b06000")
    fig.savefig(OUT / "infranet.png"); plt.close(fig)
    print("[fig] infranet.png")


def wgfusion_diagram():
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.8); ax.axis("off")
    box(ax, 0.2, 2.55, 1.2, 0.7, "IR input")
    box(ax, 1.9, 2.55, 1.6, 0.7, "IR backbone")
    box(ax, 4.0, 2.55, 1.4, 0.7, "$P_3/P_4/P_5$")
    box(ax, 0.2, 0.55, 1.2, 0.7, "RGB input")
    box(ax, 1.9, 0.55, 1.6, 0.7, "RGB backbone")
    box(ax, 4.0, 0.55, 1.4, 0.7, "$P_3/P_4/P_5$")
    for y in (2.9, 0.9):
        arrow(ax, (1.4, y), (1.9, y)); arrow(ax, (3.5, y), (4.0, y))
    # fusion boxes
    box(ax, 6.1, 1.35, 2.2, 1.2,
        "WG-Fusion\n(GAT, 17 edges)\n$f=f_{ir}+\\Delta$",
        fc="#e6f4ea", ec="#188038")
    for y in (2.9, 0.9):
        arrow(ax, (5.4, y), (6.1, 2.2 if y > 1 else 1.7))
    box(ax, 9.0, 1.35, 1.4, 1.2, "Shared\nneck")
    box(ax, 10.8, 1.35, 0.9, 1.2, "Head")
    arrow(ax, (8.3, 1.95), (9.0, 1.95))
    arrow(ax, (10.4, 1.95), (10.8, 1.95))
    ax.text(6.1, 0.2, "one fusion module per level; RGB is a gated correction, never a replacement",
            fontsize=7, color="#5f6368")
    fig.savefig(OUT / "wgfusion.png"); plt.close(fig)
    print("[fig] wgfusion.png")


# ---------------------------------------------------------------- data figures
def sota_drop():
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.4))
    labels = ["clean", "fog 1.0"]
    x = np.arange(2)
    w = 0.34
    axs[0].bar(x - w / 2, [95.8, 92.6], w, label="mAP50", color="#8ab4f8")
    axs[0].bar(x + w / 2, [66.9, 61.8], w, label="mAP50-95", color="#1a73e8")
    axs[0].set_xticks(x); axs[0].set_xticklabels(labels)
    axs[0].set_title("LLVIP: RGB+IR concat under fog")
    axs[0].legend(frameon=False, fontsize=6.5)
    axs[0].set_ylim(0, 105)
    axs[0].grid(axis="y", alpha=0.3)
    axs[1].bar([0, 1], [55.2, 48.0], color=["#8ab4f8", "#1a73e8"], width=0.55)
    axs[1].set_xticks([0, 1]); axs[1].set_xticklabels(["YOLOv12-X\n11.8 ms", "YOLOv12-S\n2.78 ms"])
    axs[1].set_title("COCO: smaller model")
    axs[1].set_ylim(0, 65)
    axs[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate([55.2, 48.0]):
        axs[1].text(i, v + 1, f"{v:.1f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "sota_drop.png"); plt.close(fig)
    print("[fig] sota_drop.png")


def ablation_ci():
    entries = [
        ("E30 - E10", "results/bootstrap_graph_vs_concat.json", "e30_v2_100ep_minus_e10_v2_100ep"),
        ("E41 - E30", "results/bootstrap_e41_vs_e30.json", "e41_v2_80ep_minus_e30_v2_100ep"),
        ("d=192 - E30", "results/bootstrap_d192_vs_e30.json", "e30d192_v2_100ep_minus_e30_v2_100ep"),
        ("E35 - E10", "results/bootstrap_graph_vs_concat.json", "e35_v2_100ep_minus_e10_v2_100ep"),
    ]
    vals = []
    for label, path, key in entries:
        p = EXP / path
        if not p.exists():
            continue
        d = json.loads(p.read_text()).get("deltas", {})
        if key in d:
            v = d[key]
            vals.append((label, v["mean"] * 100, v["ci95"][0] * 100, v["ci95"][1] * 100))
    if not vals:
        print("[skip] ablation_ci: no bootstrap files")
        return
    fig, ax = plt.subplots(figsize=(4.2, 1.2 + 0.35 * len(vals)))
    ys = np.arange(len(vals))[::-1]
    ax.axvline(0, color="black", lw=0.7)
    for y, (label, m, lo, hi) in zip(ys, vals):
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", ms=4,
                    color="#1a73e8", ecolor="#1a73e8", capsize=2)
        ax.annotate(f"{m:+.2f}", (m, y), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7)
    ax.set_yticks(ys); ax.set_yticklabels([v[0] for v in vals])
    ax.set_xlabel(r"$\Delta$AP (pp), paired bootstrap 95% CI")
    ax.grid(axis="x", alpha=0.3)
    fig.savefig(OUT / "ablation_ci.png"); plt.close(fig)
    print("[fig] ablation_ci.png")



def test_confusion():
    """Row-normalised confusion matrix on the 8,980 test split (IoU 0.45, conf 0.25)."""
    import json as _json
    gt = _json.loads((EXP / "results/gt/dv_v2_ir_test.json").read_text())
    preds = _json.loads((EXP / "results/preds/e30_v2_100ep_test.json").read_text())
    order = ["car", "truck", "bus", "van", "freight"]
    full = ["car", "truck", "bus", "van", "freight_car"]
    idx = {n: i for i, n in enumerate(full)}
    gtd, pd = {}, {}
    for a in gt["annotations"]:
        gtd.setdefault(a["image_id"], []).append(a)
    for p in preds:
        if p["score"] >= 0.25:
            pd.setdefault(p["image_id"], []).append(p)

    def iou(a, b):
        ax1, ay1, aw, ah = a; bx1, by1, bw, bh = b
        ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
        ix = max(0, min(ax2, bx2) - max(ax1, bx1))
        iy = max(0, min(ay2, by2) - max(ay1, by1))
        inter = ix * iy; u = aw * ah + bw * bh - inter
        return inter / u if u > 0 else 0

    cm = np.zeros((6, 6), int)
    for iid, gs in gtd.items():
        ps = sorted(pd.get(iid, []), key=lambda q: -q["score"])
        used = [False] * len(gs)
        for q in ps:
            best, bi = -1, -1
            for j, g in enumerate(gs):
                if used[j]:
                    continue
                v = iou(q["bbox"], g["bbox"])
                if v > best:
                    best, bi = v, j
            ci = idx[full[q["category_id"] - 1]]
            if best >= 0.45:
                used[bi] = True
                cm[idx[full[gs[bi]["category_id"] - 1]], ci] += 1
            else:
                cm[5, ci] += 1
        for j, g in enumerate(gs):
            if not used[j]:
                cm[idx[full[g["category_id"] - 1]], 5] += 1
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100

    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
    labels = order + ["background"]
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
    for i in range(6):
        for j in range(6):
            v = norm[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="% of GT row")
    ax.set_title("WG-Fusion, test split (IoU 0.45, conf 0.25)")
    fig.savefig(OUT / "confusion.png", dpi=220)
    plt.close(fig)
    print("[fig] confusion.png (test split)")

# ---------------------------------------------------------------- main
def main():
    b = BUNDLE / "images"
    copy(b / "bbox_examples/test_00106_day_rgb_raw.png", "day_rgb.png")
    copy(b / "bbox_examples/test_00106_day_ir_raw.png", "day_ir.png")
    copy(b / "bbox_examples/test_00000_night_rgb_raw.png", "night_rgb.png")
    copy(b / "bbox_examples/test_00000_night_ir_raw.png", "night_ir.png")
    draw_gt(b / "bbox_examples/test_00000_night_rgb_raw.png", "det_rgb.png", 0)
    draw_gt(b / "bbox_examples/test_00000_night_ir_raw.png", "det_ir.png", 0)
    copy(EXP / "paper/figures/fig_dataset.png", "dataset.png")
    copy(EXP / "paper/figures/qualitative/night_00107.png", "delta_viz.png")
    test_confusion()

    # degradation panels (rows: clean, blackout, blur3, shift6; right half = RGB)
    grid = cv2.imread(str(b / "degradation_examples/val_00016_day_degradation.png"))
    if grid is not None:
        h = grid.shape[0] // 4
        names = ["st_clean.png", "st_black.png", "st_blur.png", "st_shift.png"]
        for i, n in enumerate(names):
            crop = grid[i * h:(i + 1) * h, grid.shape[1] // 2:]
            cv2.imwrite(str(OUT / n), crop)
            print("[crop]", n)

    yolo_diagram()
    infranet_diagram()
    wgfusion_diagram()
    sota_drop()
    ablation_ci()
    print("done:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
