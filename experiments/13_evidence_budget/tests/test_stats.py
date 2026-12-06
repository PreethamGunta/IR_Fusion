import numpy as np

from ebudget import stats


def test_logistic_recovers_beta():
    rng = np.random.default_rng(0)
    n = 100000
    X = rng.normal(0, 1, (n, 2))
    beta = np.array([-0.3, 1.2, -0.7])
    p = 1 / (1 + np.exp(-(beta[0] + X @ beta[1:])))
    y = (rng.random(n) < p).astype(float)
    fit = stats.logistic_fit(X, y)
    assert np.all(np.abs(fit - beta) / np.abs(beta) < 0.05)


def test_auc_matches_bruteforce():
    rng = np.random.default_rng(1)
    y = rng.random(40) < 0.4
    p = rng.random(40)
    w = rng.integers(1, 4, 40).astype(float)
    fast = stats.auc(y, p, w)
    pos = np.nonzero(y)[0]
    neg = np.nonzero(~y)[0]
    num = 0.0
    for i in pos:
        for j in neg:
            num += w[i] * w[j] * (1.0 if p[i] > p[j] else (0.5 if p[i] == p[j] else 0.0))
    slow = num / (w[pos].sum() * w[neg].sum())
    assert abs(fast - slow) < 1e-12


def test_fast_weighted_auc():
    rng = np.random.default_rng(2)
    y = rng.random(200) < 0.5
    p = rng.random(200)
    f = stats.fast_weighted_auc_factory(y, p)
    w = rng.integers(1, 5, 200).astype(float)
    assert abs(f(w) - stats.auc(y, p, w)) < 1e-12


def test_holm():
    p = [0.01, 0.04, 0.03, 0.005]
    adj = stats.holm(p)
    assert adj == [0.03, 0.06, 0.06, 0.02]
