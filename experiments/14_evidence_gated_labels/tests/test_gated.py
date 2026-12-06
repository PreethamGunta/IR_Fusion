import numpy as np
import torch

from egate.gated import apply_gate, box_areas


def _batch(n=6):
    bboxes = torch.tensor([[0.5, 0.5, 0.1, 0.1]] * n)  # equal area
    return {"bboxes": bboxes, "cls": torch.zeros(n, 1), "batch_idx": torch.zeros(n),
            "img": torch.zeros(1, 3, 8, 8)}


def test_box_areas():
    b = torch.tensor([[0.5, 0.5, 0.2, 0.3]])
    assert np.allclose(box_areas(b), [0.06])


def test_gated_drops_boxes_and_aligns_weight():
    batch = _batch(4)
    d = [0.0, 1.0, 3.0, 4.0]
    out, w = apply_gate(batch, "gated", d, [1] * 4, d_star=2.5)
    assert len(out["bboxes"]) == 2 and len(out["cls"]) == 2
    assert len(out["batch_idx"]) == 2
    assert w.shape[0] == 2 and torch.all(w == 1)


def test_soft_keeps_all_and_weights():
    batch = _batch(3)
    d = [0.0, 1.0, 2.0]
    out, w = apply_gate(batch, "soft", d, [0.0, 2.5, 5.0], d_star=2.5)
    assert len(out["bboxes"]) == 3
    assert np.allclose(w.numpy(), [1.0, 1.0 - 0.6 * 0.25, 0.4], atol=1e-6)


def test_plain_keeps_all():
    batch = _batch(3)
    out, w = apply_gate(batch, "plain", [0, 1, 2], [1, 1, 1], d_star=2.5)
    assert len(out["bboxes"]) == 3
    assert torch.all(w == 1)


def test_random_keeps_count_per_tercile():
    batch = _batch(9)
    d = [0.0, 9.0, 9.0, 0.0, 9.0, 9.0, 0.0, 9.0, 9.0]
    out, _ = apply_gate(batch, "random", d, [1] * 9, d_star=2.5,
                        rng=np.random.default_rng(0))
    # 3 boxes ignored (one per tercile) -> 6 remain
    assert len(out["bboxes"]) == 6
