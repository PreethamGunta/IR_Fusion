"""Stage markers: import-level smoke tests so ready_<stage> can be produced.

These are NOT the full §8.5 invariant tests; those land with the Phase-2/3
wiring.  They keep the queue unblocked and fail loudly if a module breaks.
"""
import pytest


@pytest.mark.teacher
def test_teacher_modules_import():
    from privkd import teachers, views
    assert hasattr(views, "build_named_views")
    assert hasattr(teachers, "SoftLabelTeacher")


@pytest.mark.diag
def test_diag_scripts_exist():
    import importlib.util
    from pathlib import Path

    exp = Path(__file__).resolve().parents[1]
    for s in ("diag_d1_d4.py", "gate_b_lite.py"):
        assert (exp / "scripts" / s).exists()


@pytest.mark.a
def test_a_modules_import():
    from privkd.trainer import PrivKDTrainer
    from privkd.views import ReplayCorruptibleYOLODataset
    assert PrivKDTrainer.view_names
    assert ReplayCorruptibleYOLODataset.sev_divisor == 1


@pytest.mark.b26
def test_boxkdx_import():
    from privkd.losses import BoxKDX
    assert BoxKDX(16, 1).t_reg_max == 16


@pytest.mark.b
def test_priv_trainer_attrs():
    from privkd.trainer import PrivKDTrainer
    assert PrivKDTrainer.lambda_fscore == 0.5
    assert PrivKDTrainer.teacher_ir_input is None
