import csv
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
from check_kd_scale import median_kd_over_det  # noqa: E402

pytestmark = pytest.mark.a


def _run(tmp_path, vals):
    d = tmp_path / "run"; d.mkdir()
    with open(d / "kd_log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["kd_over_det"])
        for v in vals:
            w.writerow([v])
    return d


def test_kd_scale_in_range(tmp_path):
    assert median_kd_over_det(_run(tmp_path, [0.5, 0.6, 0.7])) == pytest.approx(0.6)


def test_kd_scale_out_of_range(tmp_path):
    assert median_kd_over_det(_run(tmp_path, [3.0, 4.0])) > 2.0
    assert median_kd_over_det(tmp_path / "nope") is None


def test_fusedkd_parts_finite():
    import torch
    from privkd.losses import FusedKD
    B, A = 1, 84
    s_head = {"boxes": torch.randn(B, 64, A), "scores": torch.randn(B, 5, A)}
    t_head = {"boxes": torch.randn(B, 64, A), "scores": torch.randn(B, 5, A)}
    s_feats = [torch.randn(B, 16, 8, 8), torch.randn(B, 32, 4, 4), torch.randn(B, 64, 2, 2)]
    fg = [torch.ones(B, 1, 8, 8), torch.ones(B, 1, 4, 4), torch.ones(B, 1, 2, 2)]
    total, items = FusedKD(16)(s_head, t_head, s_feats, s_feats, fg)
    assert torch.isfinite(total)
    assert all(torch.isfinite(v) for v in items.values())
