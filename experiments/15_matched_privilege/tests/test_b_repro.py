"""b-reproduction: PrivKDTrainer(deg/clean, no fused) == DegradedKDTrainer arm b."""
import sys
from pathlib import Path

import pytest
import torch

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
for p in (EXP / "src", REPO / "experiments/12_degraded_ir_distill/src"):
    sys.path.insert(0, str(p))

pytestmark = pytest.mark.a
CKPT = REPO / "models/pretrained/yolo12n.pt"


@pytest.mark.skipif(not CKPT.exists(), reason="no yolo12n.pt")
def test_b_reproduction():
    import privkd  # noqa: F401  (adds exp09/10/11/12 src to sys.path)
    from ultralytics.nn.tasks import DetectionModel
    from irkd.teacher_hooks import probe_channels, student_anchor_indices
    from dirkd.losses import build_kd
    from dirkd.teachers import build_teacher
    from dirkd.trainer import DegradedKDTrainer
    from privkd.trainer import PrivKDTrainer

    torch.manual_seed(0)
    model = DetectionModel("yolo12n.yaml", nc=5)
    model.train()
    _tp = REPO / "experiments/15_matched_privilege/tests/_tmp_teacher_nc5.pt"
    torch.save({"model": model}, _tp)
    teacher = build_teacher("clean_ir", _tp, device="cpu")
    anchors = student_anchor_indices(model)
    channels = probe_channels(model, anchors)

    def mk(cls):
        t = cls.__new__(cls)
        t.model = model
        t.device = torch.device("cpu")
        t.teacher = teacher
        t.decomposed = False
        t.feat_decay = False
        t.placebo = False
        t.probe = None
        t.lambda_feat = 1.0
        t._student_anchors = anchors
        t._student_channels = channels
        t._s_feats = {}
        t._s_hooks = []
        t.kd_module = build_kd(channels, teacher.channels, lambda_feat=1.0,
                               lambda_score=0.5, lambda_box=0.5, reg_max=16,
                               feat_levels=None, use_feat=True, use_score=True,
                               use_box=True)
        return t

    t_dirkd = mk(DegradedKDTrainer)
    t_priv = mk(PrivKDTrainer)
    t_priv.kd_module.load_state_dict(t_dirkd.kd_module.state_dict())
    t_priv._named_slices = {"deg": slice(0, 3), "clean": slice(3, 6)}
    t_priv.e00_input = "clean"
    t_priv.fused_ckpt = None
    t_priv.teacher_ir_input = None
    t_priv.proxy_kind = None
    t_priv.fused_teacher = None
    t_priv._fused_img = None
    t_dirkd._register_student_hooks()
    t_priv._register_student_hooks()

    g = torch.Generator().manual_seed(0)
    student_img = torch.randn(1, 3, 64, 64, generator=g)
    clean_img = torch.randn(1, 3, 64, 64, generator=g)
    batch = {"img": torch.cat([student_img, clean_img], dim=1), "bboxes":
             torch.tensor([[0.5, 0.5, 0.3, 0.3]]), "batch_idx": torch.tensor([0]),
             "cls": torch.tensor([[0.0]]), "fold": torch.tensor([0])}
    for t in (t_dirkd, t_priv):
        t._student_img = student_img
        t._teacher_img = clean_img
    with torch.no_grad():
        preds = model(student_img)
    tot_d, items_d = t_dirkd._compute_kd(batch, preds)
    tot_p, items_p = t_priv._compute_kd(batch, preds)
    assert abs(float(tot_d) - float(tot_p)) < 1e-6, (float(tot_d), float(tot_p))
    for k in items_d:
        assert abs(float(items_d[k]) - float(items_p[k])) < 1e-6, k
    for h in t_dirkd._s_hooks + t_priv._s_hooks:
        h.remove()
