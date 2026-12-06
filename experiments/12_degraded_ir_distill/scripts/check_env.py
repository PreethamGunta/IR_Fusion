#!/usr/bin/env python3
"""Environment preflight for experiment 12 (fast, CPU only).

Every eval over ``full``/``sev135`` includes ``T2_h264``, which needs PyAV
(``av``).  A missing ``av`` used to surface only after a long training run, at
the end of a 30-minute eval.  This check runs in seconds and exits 4 (BLOCKED)
with the exact install command.

    python scripts/check_env.py
"""
from __future__ import annotations

import importlib
import sys
import time

REQUIRED = {
    "torch": None,            # version is recorded, not pinned here
    "torchvision": None,
    "ultralytics": None,
    "cv2": None,
    "numpy": None,
    "yaml": None,
    "pycocotools": "pycocotools==2.0.11",
    "av": "av==18.1.1",       # tcorrupt T2_h264
}


def version(mod) -> str:
    return str(getattr(mod, "__version__", "?"))


def main() -> int:
    missing = []
    print(f"[env] python {sys.version.split()[0]} ({sys.executable})")
    for name, pin in REQUIRED.items():
        try:
            mod = importlib.import_module(name)
            print(f"[env] PASS {name:14s} {version(mod)}")
        except Exception as exc:
            missing.append((name, pin, str(exc)))
            print(f"[env] FAIL {name:14s} {exc}")
    if missing:
        print("\n[env] BLOCKED: install the missing packages in this env:")
        pkgs = " ".join((pin or name) for name, pin, _ in missing)
        print(f"    pip install {pkgs}")
        print("then re-run: python scripts/check_env.py")
        return 4
    print(f"[env] OK {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
