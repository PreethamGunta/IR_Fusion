import numpy as np

from ebudget import rebin


def test_floor_detected_at_planted_bin():
    edges = rebin.bin_edges()
    gain = np.full(len(edges), 0.01)
    gain[4:] = 0.08  # plant floor at bin 4
    env = np.full(len(edges), 0.02)
    floor = rebin.floor_dprime(gain, env, edges)
    assert abs(floor - edges[4]) < 1e-9


def test_floor_none_when_flat():
    edges = rebin.bin_edges()
    gain = np.full(len(edges), 0.01)
    env = np.full(len(edges), 0.02)
    assert rebin.floor_dprime(gain, env, edges) is None


def test_peak_bin():
    gain = np.array([0.0, 0.1, 0.5, 0.2])
    assert rebin.peak_bin(gain) == 2


def test_assign_bins_bounds():
    d = np.array([-1.5, 0.0, 2.0])
    b = rebin.assign_bins(d)
    assert b[0] == 0 and b[2] == len(rebin.bin_edges()) - 1


def test_chi2_structure_significant():
    g = np.array([0.0, 0.05, 0.1, 0.15])
    se = np.full(4, 0.005)
    assert rebin.chi2_structure(g, se) < 0.05
