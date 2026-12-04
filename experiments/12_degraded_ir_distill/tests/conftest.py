"""Test fixtures.

The shared DroneVehicle tree must never be written to: Ultralytics caches label
scans as ``labels/<split>.cache`` *next to the labels*, so a fraction-limited
build on the shared tree would overwrite the team's cache with a tiny one.  The
view tests therefore copy a small read-only subset into a scratch directory
under ``/tmp/opencode`` and build every dataset there.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))

from dirkd import paths  # noqa: E402

SCRATCH = (Path(os.environ.get("DIRKD_TMP", "/tmp"))
           / f"kx7_dirkd_tests_{os.getuid()}")

NAMES = """nc: 5
names:
  0: car
  1: truck
  2: bus
  3: van
  4: freight_car
"""


def _copy_subset(dst: Path, n: int) -> None:
    root = paths.dv_root()
    for mod in ("ir", "rgb"):
        src_img = root / mod / "images" / "train"
        src_lab = root / mod / "labels" / "train"
        (dst / mod / "images" / "train").mkdir(parents=True, exist_ok=True)
        (dst / mod / "labels" / "train").mkdir(parents=True, exist_ok=True)
        for img in sorted(src_img.glob("*.jpg"))[:n]:
            shutil.copy2(img, dst / mod / "images" / "train" / img.name)
            lab = src_lab / f"{img.stem}.txt"
            if lab.exists():
                shutil.copy2(lab, dst / mod / "labels" / "train" / lab.name)
        # val/test point at the same tiny split (no validation is run here)
        for split in ("val", "test"):
            (dst / mod / "images" / split).mkdir(parents=True, exist_ok=True)
            (dst / mod / "labels" / split).mkdir(parents=True, exist_ok=True)
            for img in sorted((dst / mod / "images" / "train").glob("*.jpg")):
                os.link(img, dst / mod / "images" / split / img.name)
                lab = dst / mod / "labels" / "train" / f"{img.stem}.txt"
                if lab.exists():
                    os.link(lab, dst / mod / "labels" / split / lab.name)


@pytest.fixture(scope="session")
def tiny_data(tmp_path_factory):
    """A 24-frame IR+RGB tree with YAMLs, under the scratch dir."""
    dst = SCRATCH / "dv_tiny"
    if not (dst / "ir" / "images" / "train").exists():
        if dst.exists():
            shutil.rmtree(dst)
        _copy_subset(dst, 24)
    out = {}
    for mod, ch in (("ir", 3), ("rgb", 3)):
        p = dst / f"{mod}.yaml"
        p.write_text(f"path: {dst / mod}\ntrain: images/train\nval: images/val\n"
                     f"test: images/test\n\n{NAMES}")
        out[mod] = str(p)
    return {"root": dst, "ir": out["ir"], "rgb": out["rgb"]}


@pytest.fixture(scope="session")
def cfg_factory():
    def make(imgsz: int = 320):
        from ultralytics.cfg import DEFAULT_CFG, get_cfg
        cfg = get_cfg(DEFAULT_CFG)
        cfg.imgsz = imgsz
        cfg.rect = False
        cfg.task = "detect"
        cfg.fraction = 1.0
        cfg.cache = False
        cfg.single_cls = False
        cfg.classes = None
        return cfg
    return make
