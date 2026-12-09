import pytest

pytestmark = pytest.mark.teacher

import pytest


def test_teacher_init_exact_equality(tmp_path):
    import privkd  # noqa: F401  (puts 09/src on sys.path)
    pytest.importorskip("gfyolo")
    import torch
    from gfyolo.model import GFYOLO
    from privkd.teacher_ft import DegIRPairTrainer, load_exact

    assert DegIRPairTrainer.__name__ == "_DegIR"
    m1 = GFYOLO("yolo12n.yaml", nc=5, ch=6, fuse="E10")
    p = tmp_path / "teacher.pt"
    torch.save({"model": m1}, p)
    m2 = GFYOLO("yolo12n.yaml", nc=5, ch=6, fuse="E10")
    load_exact(m2, p)
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    assert set(sd1) == set(sd2)
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), k


def test_deg_ir_trainer_attrs():
    from privkd.teacher_ft import DegIRPairTrainer
    assert DegIRPairTrainer.deg_ir_only is True
    assert DegIRPairTrainer.p_clean == 0.5
