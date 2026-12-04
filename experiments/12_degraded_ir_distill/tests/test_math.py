"""Numerical edge cases: zeros, empty foreground, skipped anchors, extremes."""
from __future__ import annotations

import torch

from dirkd.losses import (BoxKD, DecomposedKDScaled, FeatureKD, ScoreKD,
                          combine_losses, cos_huber_loc, fg_masks)
from dirkd.probe import LevelProbe, gaussian_nll


def test_cos_huber_loc_zero_vectors_is_finite():
    z = torch.zeros(2, 4, 8, 8)
    out = cos_huber_loc(z, z)
    assert torch.isfinite(out).all()
    assert float(out.max()) <= 0.5 + 1e-6


def test_feature_kd_without_foreground_is_finite():
    s = [torch.randn(2, 4, 8, 8), torch.randn(2, 4, 4, 4), torch.randn(2, 4, 2, 2)]
    t = [torch.randn(2, 6, 8, 8), torch.randn(2, 6, 4, 4), torch.randn(2, 6, 2, 2)]
    fg = [torch.zeros(2, 1, f.shape[-2], f.shape[-1]) for f in s]
    kd = FeatureKD([4, 4, 4], [6, 6, 6])
    loss = kd(s, t, fg)
    assert torch.isfinite(loss) and float(loss.detach()) >= 0


def test_score_kd_without_confident_anchors_is_zero():
    s = [torch.randn(2, 5, 10)]
    t = [torch.full((2, 5, 10), -20.0)]
    kd = ScoreKD()
    out = kd(s, t, [None])
    assert torch.isfinite(out) and float(out) == 0.0


def test_box_kd_without_confident_anchors_is_zero():
    s = [torch.randn(2, 64, 10)]
    t = [torch.randn(2, 64, 10)]
    scores = [torch.full((2, 5, 10), -20.0)]
    kd = BoxKD(reg_max=16)
    out = kd(s, t, scores, scores, [torch.zeros(2, 4, 4, 4)])
    assert torch.isfinite(out) and float(out) == 0.0


def test_kl_box_is_zero_for_identical_distributions():
    b = torch.randn(1, 64, 8)
    scores = [torch.zeros(1, 5, 8)]  # sigmoid = 0.5 > 0.3
    kd = BoxKD(reg_max=16)
    out = kd([b], [b], scores, scores, [torch.zeros(1, 4, 2, 4)])
    assert float(out) < 1e-6


def test_decomposed_with_zero_delta_is_finite():
    s = [torch.randn(1, 4, 8, 8), torch.randn(1, 4, 4, 4), torch.randn(1, 4, 2, 2)]
    ir = [torch.randn(1, 6, 8, 8), torch.randn(1, 6, 4, 4), torch.randn(1, 6, 2, 2)]
    delta = [torch.zeros_like(x) for x in ir]
    fg = [torch.ones(1, 1, x.shape[-2], x.shape[-1]) for x in s]
    out = DecomposedKDScaled([4, 4, 4], [6, 6, 6])(s, ir, delta, fg)
    for v in out.values():
        assert torch.isfinite(v)


def test_probe_nll_extremes_are_finite():
    mu = torch.zeros(4, 4, 8, 8)
    t = torch.ones_like(mu)
    for lv in (-12.0, 12.0):
        val = gaussian_nll(mu, torch.full_like(mu[:, :1], lv), t)
        assert torch.isfinite(val)


def test_combine_losses_vector_and_scalar():
    k = torch.tensor(1.0, requires_grad=True)
    vec = torch.tensor([1.0, 2.0, 3.0])
    total = combine_losses(vec, k, 4, warm=1.0, lambda_scale=1.0)
    assert float(total) == 6.0 + 4.0
    total.backward()
    assert float(k.grad) == 4.0


def test_fg_mask_with_no_boxes_is_empty():
    batch = {"img": torch.zeros(1, 3, 64, 64), "bboxes": torch.zeros(0, 4),
             "batch_idx": torch.zeros(0, dtype=torch.long)}
    feats = [torch.zeros(1, 4, 8, 8)]
    masks = fg_masks(batch, feats)
    assert float(masks[0].sum()) == 0.0
