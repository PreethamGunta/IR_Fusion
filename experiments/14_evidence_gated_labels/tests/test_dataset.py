"""Dataset-level tests: gate encoding + sync; corruption reproduction skips
without the node-2 DroneVehicle tree."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(REPO / "experiments" / "12_degraded_ir_distill" / "src"))

from elabels.dataset import GatedTriView  # noqa: E402
from elabels.gate import NC, encode_cls, decode_cls  # noqa: E402
from dirkd.views import PairSyncError  # noqa: E402


def _label(cls, boxes, img=(1, 3, 64, 64)):
    return {"img": torch.zeros(*img), "bboxes": torch.tensor(boxes),
            "cls": torch.tensor(cls), "ratio_pad": (0.5, 0.5)}


def test_sync_accepts_encoded_vs_plain_cls():
    a = _label([[0.0], [2.0]], [[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]])
    b = _label([[0.0 + NC * 3], [2.0]], [[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]])
    GatedTriView._assert_sync(a, b, 0)  # no raise


def test_sync_rejects_box_mismatch():
    a = _label([[0.0]], [[0.5, 0.5, 0.2, 0.2]])
    b = _label([[0.0]], [[0.4, 0.4, 0.2, 0.2]])
    with pytest.raises(PairSyncError):
        GatedTriView._assert_sync(a, b, 0)


def test_encode_decode_roundtrip_dataset():
    cls = torch.tensor([[0.0], [2.0], [4.0]])
    levels = np.array([0, 3, 6], dtype=np.int8)
    enc = torch.tensor(encode_cls(cls.numpy(), levels, NC))
    c, lv = decode_cls(enc, NC)
    assert torch.equal(c, cls)
    assert torch.equal(lv, torch.tensor([0, 3, 6], dtype=torch.float32).reshape(-1, 1))


def test_recompute_spec_matches_parent():
    # Exercised on node 2 (has the DV tree + real tcorrupt); skip here.
    from pathlib import Path as _P
    data = REPO / "experiments" / "12_degraded_ir_distill" / "configs" / "dv_ir.yaml"
    if not data.exists():
        pytest.skip("no node-2 data yaml")
    import os
    if os.environ.get("DIRKD_TCORRUPT") == "stub":
        pytest.skip("stub tcorrupt")
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.cfg import get_cfg
    from dirkd import tcorrupt_shim as tc
    from dirkd.views import attach_corruptible
    from elabels.dataset import GatedYOLODataset

    try:
        d = check_det_dataset(str(data))
    except Exception as exc:  # data not loadable on this node
        pytest.skip(f"data not loadable: {exc}")
    cfg = get_cfg()
    cfg.rect = False
    ds = build_yolo_dataset(cfg, str(d["train"]), 1, d)
    ds = attach_corruptible(ds, seed=0, families=tc.SEEN, p_clean=0.0,
                            max_chain=1, corrupt_enabled=True, encoded=True)
    gated = GatedYOLODataset.__new__(GatedYOLODataset)
    gated.__dict__ = ds.__dict__
    gated.policy = "plain"
    gated.nc = NC
    ds._ctx = [0, 0, 0]
    gated._ctx = [0, 0, 0]
    plain = ds.get_image_and_label(0)
    gated._ctx = [0, 0, 0]
    got = gated.get_image_and_label(0)
    assert np.array_equal(np.asarray(plain["img"]), np.asarray(got["img"]))
    assert gated._ctx[2] == ds._ctx[2]
