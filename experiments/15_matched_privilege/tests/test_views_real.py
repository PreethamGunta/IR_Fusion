"""CRN + FPL replay on the real DV tree (skips without it)."""
import sys
from pathlib import Path

import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
for p in (EXP / "src", REPO / "experiments/12_degraded_ir_distill/src"):
    sys.path.insert(0, str(p))

DATA = REPO / "experiments/12_degraded_ir_distill/configs/dv_ir.yaml"
pytestmark = [
    pytest.mark.a,
    pytest.mark.skipif(not DATA.exists(), reason="no node data yaml"),
]


def _ds(divisor=None):
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.cfg import get_cfg
    from dirkd import tcorrupt_shim as tc
    from dirkd.views import attach_corruptible

    d = check_det_dataset(str(DATA))
    cfg = get_cfg(); cfg.rect = False
    ds = build_yolo_dataset(cfg, str(d["train"]), 1, d, mode="train")
    ds = attach_corruptible(ds, seed=0, families=tc.SEEN, p_clean=0.0,
                            max_chain=1, corrupt_enabled=True, encoded=True)
    if divisor is not None:
        from privkd.views import ReplayCorruptibleYOLODataset
        ds.__class__ = ReplayCorruptibleYOLODataset
        ds.sev_divisor = divisor
        ds.coherent = True
    return ds


def test_replay_divisor1_reproduces_parent():
    parent = _ds()
    replay = _ds(divisor=1)
    for j in range(3):
        parent._ctx = [0, j, 0]
        a = parent.get_image_and_label(j)
        replay._ctx = [0, j, 0]
        b = replay.get_image_and_label(j)
        assert np.array_equal(np.asarray(a["img"]), np.asarray(b["img"]))
        assert replay._ctx[2] == parent._ctx[2]


def test_replay_divisor2_runs_and_advances():
    replay = _ds(divisor=2)
    replay._ctx = [0, 0, 0]
    lab = replay.get_image_and_label(0)
    assert lab["img"] is not None
    assert replay._ctx[2] >= 1
