#!/usr/bin/env python3
"""Pre-flight checks for experiment 13 (CPU only; no data required)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rec = {"ok": True, "checks": {}, "optional": {}, "utc": None}
    import time
    rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    hard_fail = False

    def chk(name, fn):
        nonlocal hard_fail
        try:
            rec["checks"][name] = fn()
        except Exception as exc:
            rec["checks"][name] = f"FAIL: {exc}"
            hard_fail = True

    def imports():
        import cv2
        import numpy
        import pycocotools
        import scipy
        import torch
        import ultralytics
        import yaml
        return {"numpy": numpy.__version__, "scipy": scipy.__version__,
                "cv2": cv2.__version__, "torch": torch.__version__,
                "ultralytics": ultralytics.__version__}

    def sk():
        try:
            import sklearn
            return sklearn.__version__
        except Exception:
            rec["optional"]["sklearn"] = "missing (NumPy fallback)"
            return "missing"

    def tcorrupt_ok():
        from ebudget import paths  # noqa: F401  (inserts EXP11/src)
        import tcorrupt as tc
        assert tc.API_VERSION == "1.0", tc.API_VERSION
        assert (EXP.parents[1] / "experiments" / "11_thermal_corruption_bench" /
                "src" / "tcorrupt" / "API_FROZEN").exists()
        return {"API_VERSION": tc.API_VERSION, "params_sha": tc.PARAMS_SHA}

    def ledger_ok():
        p = EXP / "prereg" / "FORECAST_LEDGER_v1.yaml"
        s = p.with_suffix(p.suffix + ".sha256")
        if not p.exists() or not s.exists():
            raise RuntimeError("ledger or hash missing")
        want = s.read_text().split()[0].strip()
        got = _sha(p)
        if want != got:
            raise RuntimeError("ledger sha mismatch")
        return got

    def data_ok():
        from ebudget import imageio_dv
        imgs = imageio_dv.list_images("val")
        if len(imgs) != 1469:
            raise RuntimeError(f"val image count {len(imgs)} != 1469")
        gt = EXP.parents[1] / "experiments" / "09_graph_fusion" / "results" / "gt" / \
            "dv_v2_ir_val.json"
        if not gt.exists():
            raise RuntimeError("GT missing")
        return {"n_images": len(imgs), "gt": str(gt)}

    chk("imports", imports)
    chk("sklearn", sk)
    chk("tcorrupt", tcorrupt_ok)
    chk("ledger", ledger_ok)
    chk("data", data_ok)
    lock = EXP.parents[1] / "experiments" / "11_thermal_corruption_bench" / \
        "params" / "LOCKED_v1.json"
    rec["checks"]["lock_present"] = lock.exists()
    rec["ok"] = not hard_fail
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0 if rec["ok"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
