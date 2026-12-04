#!/usr/bin/env python3
"""Build COCO ground truth for any YOLO tree (FLIR3, future datasets).

    python scripts/make_coco_gt.py --dataset-root data/flir3/warp/ir \\
        --modality ir --splits val test --classes person,car,bicycle \\
        --out-prefix results/gt/flir3_ir

Image ids follow ``gfyolo.coco_any.split_images`` (sorted file names), the
same function the exporters use, so GT and prediction ids agree by
construction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(EXP / "src"))

from gfyolo.coco_any import make_coco_gt  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True,
                    help="e.g. data/flir3/warp/ir (contains images/ and labels/)")
    ap.add_argument("--modality", default="ir")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--classes", required=True,
                    help="comma-separated class names in yaml order")
    ap.add_argument("--out-prefix", required=True,
                    help="e.g. results/gt/flir3_ir -> flir3_ir_val.json")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    if not root.is_absolute():
        root = EXP / root
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    out_prefix = Path(args.out_prefix)
    if not out_prefix.is_absolute():
        out_prefix = EXP / out_prefix
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        gt = make_coco_gt(root, classes, args.modality, split)
        out = Path(f"{out_prefix}_{split}.json")
        if out.exists():
            raise SystemExit(f"refusing to overwrite {out}")
        out.write_text(json.dumps(gt))
        side = out.with_suffix(".sha256")
        side.write_text(sha256(out) + "\n")
        print(f"[coco_gt] {root.name}/{args.modality}/{split}: "
              f"{len(gt['images'])} images, {len(gt['annotations'])} anns "
              f"-> {out}")


if __name__ == "__main__":
    main()
