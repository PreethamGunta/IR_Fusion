import numpy as np

from ebudget import cimage


def test_ridge_recovers_planted_template():
    rng = np.random.default_rng(0)
    d = 64
    w_true = rng.normal(0, 1, d)
    X = rng.normal(0, 1, (2000, d))
    y = X @ w_true + rng.normal(0, 1e-3, 2000)
    w = cimage.ridge_ci(X, y, 0.01)
    assert np.corrcoef(w, w_true)[0, 1] > 0.99


def test_ridge_alpha_cv_returns_positive():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (100, 8))
    y = X @ rng.normal(0, 1, 8)
    assert cimage.ridge_alpha_cv(X, y) > 0


def test_ideal_template_shape_and_cos():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (500, 16))
    dm = rng.normal(0, 1, 16)
    w = cimage.ideal_template(X, dm)
    assert w.shape == (16,)
    m = cimage.metrics(w, w, dm)
    assert abs(m["cos_ci_w"] - 1.0) < 1e-9
