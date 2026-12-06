import numpy as np

from egate.gate import ARMS, decide, ignored_share, size_terciles, soft_weight


def test_soft_weight_matches_prereg_formula():
    s = np.array([0.0, 2.5, 5.0])
    w = soft_weight(s)
    assert np.allclose(w, [1.0, 1.0 - 0.6 * 0.25, 0.4])
    # monotone non-increasing, bounded in [0.4, 1]
    assert w[0] > w[1] > w[2]
    assert w.min() >= 0.4 - 1e-12


def test_size_terciles_equal_count_and_bounds():
    sizes = np.arange(1, 10, dtype=float)  # 9 boxes -> 3 per tercile
    t = size_terciles(sizes)
    assert set(t.tolist()) <= {0, 1, 2}
    assert np.bincount(t).tolist() == [3, 3, 3]
    # larger boxes never land in a lower tercile
    assert t[0] <= t[4] <= t[8]


def test_plain_keeps_everything():
    d = np.array([0.1, 5.0, 2.0])
    keep, w = decide("plain", d, [3, 3, 3], [1, 2, 3], d_star=2.5)
    assert keep.all() and np.allclose(w, 1.0)


def test_gated_threshold_is_inclusive():
    d = np.array([2.49, 2.5, 2.51])
    keep, _ = decide("gated", d, [1, 1, 1], [1, 2, 3], d_star=2.5)
    assert keep.tolist() == [False, True, True]


def test_random_drops_same_count_per_tercile():
    # 9 boxes, gated drops exactly the first of each tercile (1 per tercile).
    d = np.array([0.0, 9.0, 9.0, 0.0, 9.0, 9.0, 0.0, 9.0, 9.0])
    sizes = np.arange(1, 10, dtype=float)
    gated_keep, _ = decide("gated", d, [1] * 9, sizes, d_star=2.5)
    assert (~gated_keep).sum() == 3
    rng = np.random.default_rng(0)
    keep, _ = decide("random", d, [1] * 9, sizes, d_star=2.5, rng=rng)
    t = size_terciles(sizes)
    for k in (0, 1, 2):
        idx = np.flatnonzero(t == k)
        assert (~keep[idx]).sum() == (~gated_keep[idx]).sum()


def test_ignored_share_reports_fraction():
    d = np.array([0.0, 1.0, 3.0, 4.0])
    share = ignored_share("gated", d, [1] * 4, [1, 2, 3, 4], d_star=2.5)
    assert abs(share - 0.5) < 1e-12
    assert ignored_share("plain", d, [1] * 4, [1, 2, 3, 4], 2.5) == 0.0


def test_bad_arm_raises():
    try:
        decide("nope", [1.0], [1.0], [1.0], 2.5)
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown arm")


def test_arms_tuple_is_the_prereg_set():
    assert ARMS == ("plain", "soft", "random", "gated")
