import numpy as np
import pytest
import torch

from elabels import NC, gate
from elabels.gate import IGNORE, decide_levels, encode_cls, decode_cls, size_bin, tile_severity


@pytest.fixture
def _no_dprime(monkeypatch):
    def fake(img, boxes):
        return np.asarray(boxes, dtype=float)[:, 0]  # d_fast = x1 (controllable)
    monkeypatch.setattr(gate, "_dprime_fast_all", fake)


def _call(policy, d, spec, dstar=2.5, sizes=None, seed=0, monkeypatch=None):
    n = len(d)
    monkeypatch.setattr(gate, "_dprime_fast_all",
                        lambda img, boxes: np.asarray(d, dtype=float))
    if sizes is None:
        sizes = [30.0] * n  # sqrt(w*h)
    boxes = np.array([[0, 0, s, s] for s in sizes], dtype=float)  # w=h=s
    rng = np.random.default_rng(seed)
    levels, d_fast = decide_levels("gated" if policy == "gated" else policy,
                                   np.zeros((80, 80), np.uint8), boxes, spec,
                                   dstar, rng)
    return levels, d_fast


def test_size_bin_boundaries():
    assert size_bin(10, 10) == 0
    assert size_bin(20, 20) == 1
    assert size_bin(40, 40) == 2
    assert size_bin(100, 100) == 3


def test_tile_severity():
    assert tile_severity([]) == 0
    assert tile_severity([("D1_netd", 3), ("O1_defocus", 1)]) == 3


def test_plain_all_zero(monkeypatch):
    levels, _ = _call("plain", [0.0, 5.0], [], monkeypatch=monkeypatch)
    assert levels.tolist() == [0, 0]


def test_soft_equals_severity(monkeypatch):
    levels, _ = _call("soft", [0.0, 5.0], [("D1_netd", 4)], monkeypatch=monkeypatch)
    assert levels.tolist() == [4, 4]
    levels, _ = _call("soft", [0.0, 5.0], [], monkeypatch=monkeypatch)
    assert levels.tolist() == [0, 0]


def test_gated_ignores_below_dstar(monkeypatch):
    levels, _ = _call("gated", [1.0, 2.0, 3.0], [], dstar=2.5, monkeypatch=monkeypatch)
    assert levels.tolist() == [IGNORE, IGNORE, 0]


def test_random_ignores_same_count_per_bin_and_deterministic(monkeypatch):
    d = [1.0, 3.0, 1.0, 3.0, 1.0, 3.0]  # gated ignores the three 1.0s
    sizes = [20.0, 20.0, 40.0, 40.0, 100.0, 100.0]  # one ignore per bin
    a, _ = _call("random", d, [], dstar=2.5, sizes=sizes, seed=0, monkeypatch=monkeypatch)
    b, _ = _call("random", d, [], dstar=2.5, sizes=sizes, seed=0, monkeypatch=monkeypatch)
    assert (a == IGNORE).sum() == 3
    assert (a == b).all()  # deterministic per seed


def test_encode_decode_roundtrip_numpy():
    cls = np.array([[0], [2], [4]], dtype=np.float32)
    levels = np.array([0, 3, 6], dtype=np.int8)
    enc = encode_cls(cls, levels, NC)
    c, lv = decode_cls(enc, NC)
    assert (c.reshape(-1) == cls.reshape(-1)).all()
    assert (lv.reshape(-1) == levels).all()


def test_encode_decode_roundtrip_torch():
    cls = torch.tensor([[0], [2], [4]], dtype=torch.float32)
    levels = torch.tensor([0, 3, 6], dtype=torch.float32).reshape(-1, 1)
    enc = cls + NC * levels
    c, lv = decode_cls(enc, NC)
    assert torch.equal(c, cls)
    assert torch.equal(lv, levels)
