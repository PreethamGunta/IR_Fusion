"""P5 CPU tests (marker survivor)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
for p in (EXP / "src", EXP / "scripts"):
    sys.path.insert(0, str(p))

pytestmark = pytest.mark.survivor


# 1. head patch
def test_head_patch_sets_end2end_and_counts():
    from privkd.survivor.nms_switch import patched_predict
    from ultralytics.engine import model as _m

    class FakeHead:
        end2end = None

    class FakeInner:
        def __init__(self):
            self.model = [None, FakeHead()]

    class FakeYOLO:
        def __init__(self):
            self.model = FakeInner()

        def predict(self, *a, **k):
            return self.model.model[-1].end2end

    orig = _m.Model.predict
    counter = []
    fake_as_model = FakeYOLO()
    _m.Model.predict = lambda self, *a, **k: fake_as_model.predict(*a, **k)
    try:
        with patched_predict("o2o", counter):
            from ultralytics.engine.model import Model
            got = Model.predict(fake_as_model)
        assert got is True
        assert counter == ["o2o"]
    finally:
        _m.Model.predict = orig


# 2. pred_stats
def test_pred_stats_known_answers():
    from privkd.survivor import pred_stats
    gt = {"images": [{"id": 1}], "annotations": [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]}]}
    preds = {1: [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.8},
        {"image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10], "score": 0.9},
    ]}
    gbi = pred_stats.gt_by_image(gt)
    assert pred_stats.duplicate_rate(preds, gbi) == pytest.approx(1.0)
    assert pred_stats.recall_at(preds, gbi) == pytest.approx(1.0)
    kept = pred_stats.posthoc_nms(preds, 0.7)[1]
    assert len(kept) == 2  # duplicate removed, separated kept


# 3. attn_swap on tiny FuseGATLocal
def _fuse():
    import privkd  # noqa: F401
    from testbed_gfyolo.fuse_modules import FuseGATLocal
    torch.manual_seed(0)
    return FuseGATLocal(8, d=8, r=1).eval()


def test_attn_record_replay_identity():
    from privkd.survivor import attn_swap
    m = _fuse()
    x = torch.randn(1, 8, 6, 6); z = torch.randn(1, 8, 6, 6)
    store = {}
    with torch.no_grad():
        with attn_swap.record_attn(store):
            a = m(x, z)
        with attn_swap.replay_attn(store):
            b = m(x, z)
    assert torch.equal(a, b)


def test_attn_replay_unconsumed_raises():
    from privkd.survivor import attn_swap
    m = _fuse()
    x = torch.randn(1, 8, 6, 6); z = torch.randn(1, 8, 6, 6)
    store = {}
    with torch.no_grad():
        with attn_swap.record_attn(store):
            m(x, z)
        with pytest.raises(AssertionError):
            with attn_swap.replay_attn(store):
                pass


def test_attn_temperature1_identity_and_restore():
    from privkd.survivor import attn_swap
    import testbed_gfyolo.fuse_modules as fm
    orig = fm._masked_softmax
    m = _fuse()
    x = torch.randn(1, 8, 6, 6); z = torch.randn(1, 8, 6, 6)
    with torch.no_grad():
        a = m(x, z)
        with attn_swap.temperature(1.0):
            b = m(x, z)
        with pytest.raises(RuntimeError):
            with attn_swap.record_attn({}):
                raise RuntimeError("boom")
    assert torch.equal(a, b)
    assert fm._masked_softmax is orig


def test_attn_replay_shape_mismatch_raises():
    from privkd.survivor import attn_swap
    m = _fuse()
    x = torch.randn(1, 8, 6, 6); z = torch.randn(1, 8, 6, 6)
    x2 = torch.randn(1, 8, 4, 4); z2 = torch.randn(1, 8, 4, 4)
    store = {}
    with torch.no_grad():
        with attn_swap.record_attn(store):
            m(x, z)
        with pytest.raises(ValueError):
            with attn_swap.replay_attn(store):
                m(x2, z2)


# 4. eqpower
def test_eqpower_rms_and_determinism():
    from privkd.survivor import eqpower
    for art in ("white", "colstripe", "rowstripe", "block8", "smooth"):
        r1 = eqpower.residual(art, 16.0, "stem1", (64, 64))
        r2 = eqpower.residual(art, 16.0, "stem1", (64, 64))
        assert np.array_equal(r1, r2)
        assert abs(float(np.sqrt(np.mean(r1 ** 2))) - 16.0) / 16.0 < 0.01
    r = eqpower.residual("deadline", 16.0, "stem1", (512, 512))
    assert abs(float(np.sqrt(np.mean(r ** 2))) - 16.0) / 16.0 < 0.15


def test_deadline_calibrate():
    from privkd.survivor import eqpower
    imgs = [np.full((64, 64, 3), 128, np.uint8) for _ in range(5)]
    f = eqpower.calibrate_deadline(imgs, 16.0)
    assert 0.005 <= f <= 0.25


# 5. verdict boundaries
def test_verdict_a_boundaries():
    sys.path.insert(0, str(EXP / "scripts"))
    from survivor_a_stats import decide_a
    _m = ("S1_lowcontrast", "O1_defocus", "D1_netd", "A1_fog", "G1_altitude", "O2_inertia")
    _ph = ("O3_biasfield", "P1_agc")
    ops = {s: {**{o: 3.0 for o in _m}, **{o: 1.0 for o in _ph}} for s in (0, 1, 2)}
    v = decide_a({0: 2.0, 1: 2.0, 2: 2.0}, ops)
    assert v["verdict"] == "ALIVE"
    v = decide_a({0: 1.0, 1: 1.0, 2: 1.0}, ops)
    assert v["verdict"] == "WEAK"
    v = decide_a({0: 0.4, 1: 0.4, 2: 0.4}, ops)
    assert v["verdict"] == "DEAD"
    v = decide_a({0: 2.0, 1: -1.0, 2: 2.0}, ops)
    assert v["verdict"] == "DEAD"


def test_verdict_b_boundaries():
    sys.path.insert(0, str(EXP / "scripts"))
    from survivor_b_stats import verdict_b
    v = verdict_b(0.6, 0.3, 5.0, 1.0, 1.2, 0.4)
    assert v["verdict"] == "ALIVE" and v["test1"] == "PASS"
    v = verdict_b(0.6, 0.3, 5.0, 1.0, 1.2, 0.1)
    assert v["verdict"] == "ALIVE" and v["test1"] == "PASS-1SEED"
    v = verdict_b(0.6, 0.3, 1.0, 1.0, 1.2, 0.4)
    assert v["verdict"] == "PARTIAL"
    v = verdict_b(0.1, 0.3, 5.0, 1.0, 1.2, 0.4)
    assert v["verdict"] == "DEAD"


# 6. make_queue include
def test_make_queue_include(tmp_path):
    import importlib
    sys.path.insert(0, str(EXP / "scripts"))
    mq = importlib.import_module("make_queue_15")
    extra = mq.EXP / "slurm/extra_items_n1.yaml"
    assert extra.exists()
    assert len(mq._extra_items()) >= 10
    bak = extra.with_suffix(".bak")
    extra.rename(bak)
    try:
        assert mq._extra_items() == []
    finally:
        bak.rename(extra)
