"""Loss-scale, purity and guard tests for dirkd."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import numpy as np
import torch
import torch.nn.functional as F

from dirkd import REPO
from dirkd.losses import (BoxKD, FeatureKD, KDLosses, combine_losses, fg_masks,
                          split_head)
from dirkd.trainer import DegradedKDTrainer

PRET = REPO / "models" / "pretrained"


def _tiny_det(nc=5):
    from ultralytics.nn.tasks import DetectionModel
    torch.manual_seed(0)
    return DetectionModel("yolo12n.yaml", nc=nc, ch=3, verbose=False)


def test_kd_gradient_is_batch_size():
    for bs, warm, scale in ((4, 1.0, 1.0), (16, 1.0, 1.0), (16, 0.5, 2.0)):
        K = torch.tensor(0.7, requires_grad=True)
        det = torch.tensor(2.0)
        total = combine_losses(det, K, bs, warm=warm, lambda_scale=scale)
        total.backward()
        assert K.grad.item() == pytest.approx(bs * warm * scale), (
            "the KD term must enter as bs * ramp * lambda_scale * KD once")


def test_ramp_is_one_third_on_epoch_zero():
    epoch, ramp_epochs = 0, 3
    warm = min(1.0, (epoch + 1.0) / ramp_epochs)
    assert warm == pytest.approx(1 / 3)


def test_kd_over_det_logged(tmp_path):
    t = object.__new__(DegradedKDTrainer)
    t.save_dir = tmp_path
    t.epoch = 0
    t._kd_iter = 0
    t._kd_log = []
    t._last_kd_over_det = []
    for _ in range(50):
        t._log_kd(1.0, torch.tensor(0.2),
                  {"kd_feat": torch.tensor(0.2)}, 1.0, 16.0)
    rows = list(csv.DictReader((tmp_path / "kd_log.csv").open()))
    assert rows and "kd_over_det" in rows[0]
    assert float(rows[0]["kd_over_det"]) == pytest.approx(0.2, rel=1e-4)


def test_gradients_projector_and_backbone_teacher_frozen():
    model = _tiny_det()
    from irkd.teacher_hooks import student_anchor_indices
    anchors = student_anchor_indices(model)
    feats = {}
    hooks = [model.model[i].register_forward_hook(
        lambda _m, _i, o, i=i: feats.__setitem__(i, o)) for i in anchors]
    try:
        model.train()
        preds = model(torch.randn(2, 3, 128, 128))
    finally:
        for h in hooks:
            h.remove()
    s_feats = [feats[i] for i in anchors]
    t_feats = [torch.randn(f.shape[0], f.shape[1] + 8, f.shape[-2], f.shape[-1],
                           requires_grad=False) * 0.5 for f in s_feats]
    fg = [torch.ones(f.shape[0], 1, f.shape[-2], f.shape[-1]) for f in s_feats]

    kd = FeatureKD([f.shape[1] for f in s_feats],
                   [t.shape[1] for t in t_feats])
    loss = kd(s_feats, t_feats, fg)
    loss.backward()
    for p in kd.parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) > 0
    backbone = [p for n, p in model.named_parameters()
                if not n.startswith("model.2")]  # some neck/head parts unused by feat KD
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in backbone)
    assert all(not t.requires_grad for t in t_feats)


def test_student_purity(tmp_path):
    model = _tiny_det()
    keys = set(model.state_dict())
    ckpt = tmp_path / "student.pt"
    torch.save({"model": model.half(), "epoch": 0}, ckpt)
    from ultralytics import YOLO
    y = YOLO(str(ckpt))
    assert set(y.model.state_dict()) == keys
    assert not any(isinstance(m, (FeatureKD, KDLosses))
                   for m in y.model.modules())
    out = y.model(torch.zeros(1, 3, 128, 128))
    assert out is not None
    with torch.no_grad():
        res = y.predict(torch.zeros(1, 3, 128, 128), verbose=False, device="cpu")
    assert len(res) == 1


def test_fg_mask_toy_box():
    batch = {"img": torch.zeros(1, 3, 64, 64),
             "bboxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
             "batch_idx": torch.tensor([0])}
    feats = [torch.zeros(1, 4, 8, 8), torch.zeros(1, 4, 4, 4),
             torch.zeros(1, 4, 2, 2)]
    masks = fg_masks(batch, feats)
    assert [m.shape[-2:] for m in masks] == [(8, 8), (4, 4), (2, 2)]
    assert float(masks[0].sum()) == pytest.approx(16.0)  # 4x4 cells
    assert float(masks[1].sum()) == pytest.approx(4.0)
    assert float(masks[2].sum()) == pytest.approx(1.0)

    batch["bboxes"] = torch.tensor([[0.5, 0.5, 1.0, 1.0]])
    full = fg_masks(batch, feats)
    assert float(full[0].sum()) == pytest.approx(64.0)


def test_criterion_patch_keeps_preds_and_scale():
    """The trainer swaps ``model.criterion``; ``model.loss`` must pass preds."""
    from dirkd.trainer import _KDCriterion

    model = _tiny_det()
    model.train()
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    model.args = get_cfg(DEFAULT_CFG)
    t = object.__new__(DegradedKDTrainer)
    t._nonfinite = 0
    t.epoch = 0
    t.kd_ramp_epochs = 3
    t.lambda_scale = 1.0
    t.kd_module = object()  # non-None: KD path is active
    t._compute_kd = lambda batch, preds: (torch.tensor(0.5),
                                          {"kd_test": torch.tensor(0.5)})
    t._log_kd = lambda *a, **k: None
    seen = {}
    t._compute_kd_orig = t._compute_kd

    def compute(batch, preds):
        seen["preds"] = preds
        return t._compute_kd_orig(batch, preds)

    t._compute_kd = compute
    live = getattr(model, "_orig_mod", model)
    t._stock_criterion = getattr(live, "criterion", None) or live.init_criterion()
    live.criterion = _KDCriterion(t, t._stock_criterion)

    batch = {"img": torch.randn(2, 3, 128, 128),
             "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]]),
             "batch_idx": torch.tensor([0, 1]),
             "cls": torch.tensor([[0.0], [1.0]])}
    total, items = model.loss(batch)
    assert seen["preds"] is not None, "preds were lost (double-forward bug)"
    det, _stock_items = t._stock_criterion(seen["preds"], batch)
    expected = (det.sum() + 2 * (1 / 3) * 0.5).detach()
    assert float(total.detach()) == pytest.approx(float(expected), rel=1e-5)
    assert "kd_test" in items


def test_teacher_head_matches_yolo_predict():
    """Acceptance: raw head + NMS reproduces YOLO.predict (IoU > 0.99)."""
    import cv2
    from dirkd import paths
    from dirkd.teachers import build_teacher, decode_head

    ckpt = paths.ref_e00()
    if not ckpt.exists():
        pytest.skip("E00 reference checkpoint not copied (run bootstrap_node.py)")
    imgs = sorted((paths.dv_root() / "ir" / "images" / "val").glob("*.jpg"))
    if not imgs:
        pytest.skip("no DroneVehicle val image")
    t = build_teacher("clean_ir", ckpt, device="cpu")
    assert all(not p.requires_grad for p in t.model.parameters())

    from ultralytics import YOLO

    y = YOLO(str(ckpt))
    # Feed both paths the *same* 640x640 geometry so LetterBox(auto=True) in
    # the predictor cannot change the input behind our back.
    bgr = cv2.resize(cv2.imread(str(imgs[0])), (640, 640))
    ref = y.predict(bgr, imgsz=640, conf=0.001, iou=0.6, max_det=100,
                    device="cpu", verbose=False)[0]
    if len(ref.boxes) < 3:
        pytest.skip("val image produced too few detections")
    rgb = bgr[..., ::-1].copy()  # predictor converts BGR -> RGB
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
    out = t(x)
    dets = decode_head(t.model, out["head"], conf=0.001, iou=0.6, max_det=100)[0]
    assert dets is not None and len(dets) == len(ref.boxes), (
        f"teacher NMS {0 if dets is None else len(dets)} vs predict {len(ref.boxes)}")

    # Box geometry is compared above the boundary: at conf 0.001 a handful of
    # near-threshold boxes differ by 1-2 px between the predictor's AutoBackend
    # and the raw module.  At conf >= 0.05 the boxes must be identical.
    ref05 = y.predict(bgr, imgsz=640, conf=0.05, iou=0.6, max_det=100,
                      device="cpu", verbose=False)[0]
    dets05 = decode_head(t.model, out["head"], conf=0.05, iou=0.6,
                         max_det=100)[0]
    assert len(dets05) == len(ref05.boxes), "count mismatch at conf 0.05"
    A = dets05[:, :4].cpu().numpy()
    B = ref05.boxes.xyxy.cpu().numpy()

    def _iou(a, b):
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        aa = (a[2] - a[0]) * (a[3] - a[1])
        bb = (b[2] - b[0]) * (b[3] - b[1])
        return inter / max(aa + bb - inter, 1e-9)

    used, matched = set(), []
    for b in B:
        value, a = max(((_iou(A[j], b), j) for j in range(len(A))
                        if j not in used), default=(0.0, -1))
        if a >= 0:
            used.add(a)
        matched.append(value)
    assert float(np.min(matched)) > 0.99, f"min IoU {min(matched):.4f}"


def test_yolo26_e2e_loss_plus_kd_one_step():
    p = PRET / "yolo26n.pt"
    if not p.exists():
        pytest.skip("yolo26n.pt not downloaded")
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    model = YOLO(str(p)).model
    model.args = get_cfg(DEFAULT_CFG)  # the loss reads hyp.box/cls/dfl attributes
    model.train()
    for par in model.parameters():
        par.requires_grad_(True)
    cap = {}
    det = model.model[-1]
    h = det.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("feats", inp[0]))
    try:
        preds = model(torch.randn(1, 3, 128, 128))
    finally:
        h.remove()
    assert int(det.reg_max) == 1 and "one2many" in preds
    batch = {"img": torch.randn(1, 3, 128, 128),
             "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
             "batch_idx": torch.tensor([0]),
             "cls": torch.tensor([[0.0]])}
    loss, items = model.loss(batch, preds)
    feats = [f.detach().clone() for f in cap["feats"]]
    fg = [torch.ones(1, 1, f.shape[-2], f.shape[-1]) for f in feats]
    kd = KDLosses([f.shape[1] for f in feats], [f.shape[1] for f in feats],
                  reg_max=1, use_feat=True, use_score=True, use_box=True)
    kd_total, _ = kd(feats, feats, preds["one2many"], preds["one2many"], fg)
    total = combine_losses(loss, kd_total, 1, warm=1.0, lambda_scale=1.0)
    total.backward()
    assert torch.isfinite(total)
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in model.parameters())
