import pytest

pytestmark = pytest.mark.a

import json
import sys
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import decide  # noqa: E402


def _setup(tmp_path):
    (tmp_path / "results" / "eval").mkdir(parents=True, exist_ok=True)
    decide.E = tmp_path
    decide.DEC = tmp_path / "results" / "decide"
    decide.DEC.mkdir(parents=True, exist_ok=True)
    decide.SHARE = tmp_path / "share"


def _eval(tmp_path, run, h):
    p = tmp_path / "results" / "eval" / f"{run}_val_sev135.json"
    p.write_text(json.dumps({"mPC_heldout_primary_excl_S2": h / 100.0,
                             "mPC_heldout": h / 100.0, "clean": {"AP": h / 100.0}}))


def _arm(tmp_path, arm, vals):
    for k, v in vals.items():
        _eval(tmp_path, f"{arm}_yolo12s_s{k}_e60", v)


def test_missing_inputs_no_flag(tmp_path):
    _setup(tmp_path)
    out = decide.run("auto")
    assert not (decide.DEC / "RM_alive.flag").exists()
    assert out["flags"] == {}


def test_rm_alive(tmp_path):
    _setup(tmp_path)
    _arm(tmp_path, "fusedLM", {0: 52.0, 1: 52.2})
    _arm(tmp_path, "fusedLCp", {0: 51.0, 1: 51.1})
    _arm(tmp_path, "fusedLclean", {0: 51.2, 1: 51.3})
    decide.run("auto")
    assert (decide.DEC / "RM_alive.flag").exists()


def test_rm_not_alive_when_one_seed_negative(tmp_path):
    _setup(tmp_path)
    _arm(tmp_path, "fusedLM", {0: 52.0, 1: 50.0})
    _arm(tmp_path, "fusedLCp", {0: 51.0, 1: 51.1})
    _arm(tmp_path, "fusedLclean", {0: 51.2, 1: 51.3})
    decide.run("auto")
    assert not (decide.DEC / "RM_alive.flag").exists()
    assert (decide.DEC / "RM_notalive.flag").exists()


def test_flags_never_flip(tmp_path):
    _setup(tmp_path)
    _arm(tmp_path, "fusedLM", {0: 52.0, 1: 52.2})
    _arm(tmp_path, "fusedLCp", {0: 51.0, 1: 51.1})
    _arm(tmp_path, "fusedLclean", {0: 51.2, 1: 51.3})
    decide.run("auto")
    before = (decide.DEC / "RM_alive.flag").read_text()
    _arm(tmp_path, "fusedLM", {0: 40.0, 1: 40.0})
    decide.run("auto")
    assert (decide.DEC / "RM_alive.flag").exists()
    assert (decide.DEC / "RM_alive.flag").read_text() == before


def test_theta_raised_when_sd0_large(tmp_path):
    _setup(tmp_path)
    # anchors b-a have sd ~0.11; inject a/b evals with large spread instead
    _arm(tmp_path, "a", {0: 50.0, 1: 52.0})
    _arm(tmp_path, "b", {0: 52.0, 1: 50.0})
    out = decide.run("auto")
    assert out["theta"] > 0.3


def test_r2_pending_no_flag_under_2seeds(tmp_path):
    _setup(tmp_path)
    _arm(tmp_path, "fusedLM", {0: 52.0})  # single seed only
    import decide as dm
    out = dm.run("auto")
    assert "R2" in out["verdict"] and "PENDING" in out["verdict"]["R2"]
    assert not (dm.DEC / "R2_dead.flag").exists()
    assert not (dm.DEC / "R2_alive.flag").exists()


def test_rebaseline_anchors_stand(tmp_path):
    _setup(tmp_path)
    _arm(tmp_path, "b_rerun", {0: 51.4, 1: 50.7})  # within 0.3 of anchors mean 50.98
    import decide as dm
    out = dm.run("auto")
    assert "anchors stand" in out["verdict"].get("REBASELINE_RESOLUTION", "")


def test_rebaseline_drift_uses_rerun(tmp_path):
    _setup(tmp_path)
    _arm(tmp_path, "b_rerun", {0: 49.0, 1: 49.2})  # drifted
    import decide as dm
    out = dm.run("auto")
    assert "drift confirmed" in out["verdict"].get("REBASELINE_RESOLUTION", "")


def test_final_writes_final_flags(tmp_path):
    _setup(tmp_path)
    _arm(tmp_path, "fusedLM", {0: 52.0, 1: 52.2})
    _arm(tmp_path, "fusedLCp", {0: 51.0, 1: 51.1})
    _arm(tmp_path, "fusedLclean", {0: 51.2, 1: 51.3})
    import decide as dm
    dm.run("final")
    assert (dm.DEC / "RM_alive.flag").exists()
    assert (dm.DEC / "RM_alive_final.flag").exists()
    assert (dm.DEC / "branch.json").exists()
