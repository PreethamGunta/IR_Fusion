"""Numeric FPL coherence: replay residual must correlate >0.9 with student residual."""
import sys
from pathlib import Path

import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
for p in (EXP / "src", REPO / "experiments/12_degraded_ir_distill/src"):
    sys.path.insert(0, str(p))

DATA = REPO / "experiments/12_degraded_ir_distill/configs/dv_ir.yaml"
pytestmark = [pytest.mark.a, pytest.mark.skipif(not DATA.exists(), reason="no data yaml")]


def _ds(corrupt=True, divisor=1, coherent=True):
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.cfg import get_cfg
    from dirkd import tcorrupt_shim as tc
    from dirkd.views import attach_corruptible

    d = check_det_dataset(str(DATA))
    cfg = get_cfg(); cfg.rect = False
    ds = build_yolo_dataset(cfg, str(d["train"]), 1, d, mode="train")
    ds = attach_corruptible(ds, seed=0, families=tc.SEEN, p_clean=0.0,
                            max_chain=1, corrupt_enabled=corrupt, encoded=True)
    if divisor != 1:
        from privkd.views import ReplayCorruptibleYOLODataset
        ds.__class__ = ReplayCorruptibleYOLODataset
        ds.sev_divisor = divisor
        ds.coherent = coherent
    return ds


def _find_d1():
    from dirkd import tcorrupt_shim as tc
    for j in range(200):
        rng = np.random.default_rng(tc.seed_for(0, "train", 0, 0, j, 0))
        spec = tc.sample_train_spec(rng, tc.SEEN, p_clean=0.0, max_chain=1)
        if spec and spec[0][0] == "D1_netd" and spec[0][1] >= 3:
            return j, spec
    return None, None


def test_fpl_coherent_correlation():
    j, spec = _find_d1()
    if j is None:
        pytest.skip("no D1_netd sev>=3 tile in first 200")
    parent = _ds(corrupt=True)
    clean = _ds(corrupt=False)
    coh = _ds(corrupt=True, divisor=2, coherent=True)
    inc = _ds(corrupt=True, divisor=2, coherent=False)

    def img(ds):
        ds._ctx = [0, 0, 0]
        return np.asarray(ds.get_image_and_label(j)["img"], dtype=np.float64)

    c, s = img(clean), img(parent)
    r_coh = img(coh) - c
    r_inc = img(inc) - c
    r_stu = s - c
    corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    assert corr(r_coh, r_stu) > 0.9, (spec, corr(r_coh, r_stu))
    assert corr(r_inc, r_stu) < corr(r_coh, r_stu)
