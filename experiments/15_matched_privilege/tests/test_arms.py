import pytest

pytestmark = pytest.mark.p0

from privkd.arms import ARM_TRAINER, PRIV_ARMS, trainer_for


def test_p0_arms_use_dirkd():
    for a in ("a26", "brerun", "b_e75", "bnoP5"):
        assert a in PRIV_ARMS
        assert trainer_for(a) == "dirkd"


def test_new_arms_use_priv():
    for a in ("fusedLM", "fusedLCp", "fplhalf", "b26", "cmpfull"):
        assert a in PRIV_ARMS
        assert trainer_for(a) == "priv"


def test_bnoP5_feat_levels():
    assert PRIV_ARMS["bnoP5"].feat_levels == (0, 1)
    assert PRIV_ARMS["bnoP5"].teacher == "clean_ir"
