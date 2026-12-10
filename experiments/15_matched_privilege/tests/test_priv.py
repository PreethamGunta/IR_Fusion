import pytest

pytestmark = pytest.mark.a

import torch

from privkd.trainer import PrivKDTrainer


def _trainer(input_kind):
    t = PrivKDTrainer.__new__(PrivKDTrainer)
    t._named_slices = {"deg": slice(0, 3), "clean": slice(3, 6), "rgb": slice(6, 9)}
    t.e00_input = "clean"
    t.teacher_ir_input = input_kind
    t.fused_ckpt = "fake.pt"
    t.device = torch.device("cpu")
    from types import SimpleNamespace
    t.args = SimpleNamespace(multi_scale=0.0)
    return t


def test_omega_identity_matched():
    img = torch.arange(2 * 9 * 4 * 4, dtype=torch.float32).reshape(2, 9, 4, 4)
    t = _trainer("matched")
    batch = {"img": img.clone(), "fold": [0, 0]}
    conv = img.float() / 255
    out = t.preprocess_batch(batch)
    assert torch.equal(t._student_img, conv[:, 0:3])
    assert torch.equal(t._teacher_img, conv[:, 3:6])
    assert torch.equal(t._fused_img[:, :3], t._student_img)
    assert torch.equal(t._fused_img[:, 3:6], conv[:, 6:9])


def test_omega_identity_clean():
    img = torch.arange(2 * 9 * 4 * 4, dtype=torch.float32).reshape(2, 9, 4, 4)
    t = _trainer("clean")
    conv = img.float() / 255
    t.preprocess_batch({"img": img.clone(), "fold": [0, 0]})
    assert torch.equal(t._fused_img[:, :3], conv[:, 3:6])
    assert not torch.equal(t._fused_img[:, :3], t._student_img)


def test_teacher_frozen():
    import pytest
    from pathlib import Path
    ck = Path(__file__).resolve().parents[3] / "models/pretrained/yolo12n.pt"
    if not ck.exists():
        pytest.skip("no yolo12n.pt")
    from privkd.teachers import SoftLabelTeacher
    s = SoftLabelTeacher(str(ck), "clean_ir")
    assert s.t.model.training is False
    assert all(not p.requires_grad for p in s.t.model.parameters())


def test_boxkdx_swap_helper():
    # PrivKDTrainer replaces stock BoxKD when student/teacher reg_max differ:
    # simulate via a fake kd_module + BoxKDX shapes (teacher DFL 64ch, student 4ch)
    import torch
    from privkd.losses import BoxKDX
    B, A = 1, 4
    loss = BoxKDX(16, 1)(torch.randn(B, A, 4), torch.randn(B, A, 64),
                          torch.randn(B, A, 5), torch.randn(B, A, 5),
                          [torch.randn(B, 16, 8, 8)])
    assert torch.isfinite(loss)
