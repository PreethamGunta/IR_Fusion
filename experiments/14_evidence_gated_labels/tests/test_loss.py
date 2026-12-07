import torch
import pytest

from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss

from elabels.loss import WeightedDetectionLoss
from elabels.gate import LEVEL_WEIGHTS


@pytest.fixture(scope="module")
def model():
    m = DetectionModel("yolo12n.yaml", nc=5)
    m.args = get_cfg()
    return m.eval()


def _preds(m):
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out = m(x)
    return out[1] if isinstance(out, tuple) else out


def _batch(cls=None, bboxes=None, level=None):
    if bboxes is None:
        bboxes = torch.tensor([[0.5, 0.5, 0.3, 0.3], [0.25, 0.25, 0.2, 0.2]],
                              dtype=torch.float32)
    if cls is None:
        cls = torch.tensor([[0.0], [2.0]])
    n = bboxes.shape[0]
    batch = {"batch_idx": torch.zeros(n, dtype=torch.long),
             "cls": cls, "bboxes": bboxes}
    if level is not None:
        batch["level"] = torch.as_tensor(level, dtype=torch.float32).reshape(-1, 1)
    return batch


def test_level0_equals_stock(model):
    preds = _preds(model)
    stock = v8DetectionLoss(model)
    weighted = WeightedDetectionLoss(model)
    b = _batch(level=[[0.0], [0.0]])
    lw = weighted(preds, b)
    ls = stock(preds, b)
    assert torch.allclose(lw[0], ls[0], atol=1e-6, rtol=1e-6)
    for k in ("box_loss", "cls_loss", "dfl_loss"):
        assert torch.allclose(lw[1][k], ls[1][k], atol=1e-6, rtol=1e-6)


def test_validation_batch_without_level_works(model):
    preds = _preds(model)
    weighted = WeightedDetectionLoss(model)
    b = _batch()
    lw = weighted(preds, b)
    assert torch.isfinite(lw[0]).all()


def test_ignored_gt_zeroes_box_and_dfl(model):
    preds = _preds(model)
    weighted = WeightedDetectionLoss(model)
    b = _batch(level=[[6.0], [6.0]])  # both boxes ignored
    lw = weighted(preds, b)
    # box/DFL have no fg anchors (all ignored) -> zero (pre-gain values are 0)
    assert float(lw[0][0]) == 0.0
    assert float(lw[0][2]) == 0.0


def test_soft_level_scales_cls(model):
    preds = _preds(model)
    weighted = WeightedDetectionLoss(model)
    b0 = _batch(level=[[0.0], [0.0]])
    b3 = _batch(level=[[3.0], [3.0]])
    l0 = weighted(preds, b0)[0]
    l3 = weighted(preds, b3)[0]
    # soft level 3 down-weights the fg cls/box contribution, so the total is lower
    assert float(l3.sum()) < float(l0.sum())


def test_level_weights_lookup():
    assert LEVEL_WEIGHTS[0] == 1.0 and LEVEL_WEIGHTS[6] == 0.0
