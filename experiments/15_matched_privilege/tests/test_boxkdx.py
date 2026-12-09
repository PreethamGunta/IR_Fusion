import torch
import pytest

from privkd.losses import BoxKDX

pytestmark = pytest.mark.b26


def test_boxkdx_finite():
    B, A = 2, 5
    loss = BoxKDX(16, 1)(torch.randn(B, A, 4), torch.randn(B, A, 64),
                         torch.randn(B, A, 5), torch.randn(B, A, 5),
                         [torch.randn(B, 16, 8, 8)])
    assert torch.isfinite(loss)
