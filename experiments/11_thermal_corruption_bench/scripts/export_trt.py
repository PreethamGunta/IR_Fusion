#!/usr/bin/env python3
"""TensorRT export for C4 (FP16 / INT8)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"


def _calib_yaml(root: Path, out: Path, split: str) -> Path:
    imgs = root / "ir" / "images" / split
    if not imgs.exists():
        raise SystemExit(f"missing calibration images: {imgs}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"path: {root}\ntrain: ir/images/{split}\nval: ir/images/{split}\n"
        "nc: 5\nnames: [car, truck, bus, van, freight_car]\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib-split", default="val")
    ap.add_argument("--dataset-root", default=str(EXP09 / "data" / "dronevehicle_v2" / "yolo"))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    try:
        import tensorrt  # noqa: F401
    except Exception:
        print("BLOCKED: tensorrt is not installed. Create a separate env with "
              "`pip install tensorrt` (do not disturb gateir).")
        raise SystemExit(3)

    from ultralytics import YOLO

    calib = None
    if args.int8:
        calib = _calib_yaml(Path(args.dataset_root),
                            EXP / "results" / "calib_clean.yaml", args.calib_split)
        print(f"[export_trt] INT8 calibration on clean split: {calib}")
        print("[export_trt] NOTE: corrupted-calibration ablation needs a custom "
              "TensorRT calibrator; it is not silently substituted with clean.")

    engine = YOLO(args.weights).export(
        format="engine", half=bool(args.half), int8=bool(args.int8),
        imgsz=(512, 640), batch=1, data=str(calib) if calib else None,
        device=args.device)
    out = Path(args.out or engine)
    print(json.dumps({"weights": args.weights, "engine": str(engine),
                      "out": str(out), "half": bool(args.half),
                      "int8": bool(args.int8)}, indent=1))


if __name__ == "__main__":
    main()
