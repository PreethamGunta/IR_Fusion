import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "scripts"))

from h3_gate import compute_verdict  # noqa: E402


def _arms(gated, plain, soft, random):
    return {"gated": gated, "plain": plain, "soft": soft, "random": random}


def test_pass_path():
    v = compute_verdict(
        _arms([0.62, 0.63, 0.61, 0.62, 0.63],
              [0.60, 0.61, 0.59, 0.60, 0.61],
              [0.61, 0.62, 0.60, 0.61, 0.62],
              [0.59, 0.59, 0.59, 0.59, 0.59]),
        [0.12] * 5)
    assert v["H3"]["decision"] == "PASS"
    assert v["H3_share"]["pass"] is True


def test_kill_when_gated_near_random():
    v = compute_verdict(
        _arms([0.601] * 5, [0.59] * 5, [0.60] * 5, [0.600] * 5), [0.12] * 5)
    assert v["H3"]["decision"] == "FAIL"
    assert "random" in v["H3"]["reason"]


def test_kill_when_primary_below_0p2():
    v = compute_verdict(
        _arms([0.600] * 5, [0.599] * 5, [0.60] * 5, [0.50] * 5), [0.12] * 5)
    assert v["H3"]["decision"] == "FAIL"
    assert "0.2 pp" in v["H3"]["reason"]


def test_share_pass_range():
    v = compute_verdict(
        _arms([0.62] * 5, [0.60] * 5, [0.61] * 5, [0.59] * 5), [0.12] * 5)
    assert v["H3_share"]["pass"] is True
    v2 = compute_verdict(
        _arms([0.62] * 5, [0.60] * 5, [0.61] * 5, [0.59] * 5), [0.01] * 5)
    assert v2["H3_share"]["pass"] is False
