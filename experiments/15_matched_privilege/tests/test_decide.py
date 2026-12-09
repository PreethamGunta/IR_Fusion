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
