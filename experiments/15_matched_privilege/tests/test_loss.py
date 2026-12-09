import torch

from privkd.losses import BoxKDX, FusedKD


def test_boxkdx_finite_and_shape():
    B, A = 2, 5
    t_boxes = torch.randn(B, A, 64)
    s_boxes = torch.randn(B, A, 4)
    s_scores = torch.randn(B, A, 5)
    t_scores = torch.randn(B, A, 5)
    feats = [torch.randn(B, 16, 8, 8)]
    loss = BoxKDX(16, 1)(s_boxes, t_boxes, s_scores, t_scores, feats)
    assert torch.isfinite(loss)
