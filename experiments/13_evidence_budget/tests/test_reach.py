import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))

from x07_reach import _synthetic  # noqa: E402


def test_reach_synthetic_sane():
    rec = _synthetic(Path("/tmp"))
    assert 0.0 <= rec["irf"] <= 1.0
    assert rec["G"] > 0
    assert rec["seed_null"] >= 0
