import numpy as np

from ebudget import dprime, observer_noise


def test_field_variance_and_psd():
    L = 128
    sigma = 10.0
    for kind in observer_noise.KINDS:
        var = []
        powr = []
        for s in range(64):
            f = observer_noise.noise_field(kind, (L, L), sigma, np.random.default_rng(s))
            var.append(float(np.var(f)))
            P = dprime.periodogram(f, np.ones((L, L)))
            powr.append(float(P.sum()) / (sigma ** 2 * L * L))
        assert abs(np.mean(var) / sigma ** 2 - 1) < 0.05, (kind, np.mean(var))
        assert abs(np.mean(powr) - 1) < 0.10, (kind, np.mean(powr))
        N = observer_noise.noise_psd(kind, L, sigma)
        assert abs(N.sum() / (sigma ** 2 * L * L) - 1) < 0.01, kind


def test_add_noise_deterministic():
    img = np.full((32, 32), 100, np.uint8)
    a = observer_noise.add_noise(img, "W", 5.0, 7)
    b = observer_noise.add_noise(img, "W", 5.0, 7)
    c = observer_noise.add_noise(img, "W", 5.0, 8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.dtype == np.uint8
    assert np.array_equal(observer_noise.add_noise(img, "W", 0.0, 1), img)
