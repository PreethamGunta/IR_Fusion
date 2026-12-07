import numpy as np
import pytest

from ebudget import observer_noise


def test_add_noise_deterministic_per_seed():
    rng = np.random.default_rng(0)
    img = (rng.normal(128, 20, (32, 32))).clip(0, 255).astype(np.uint8)
    a = observer_noise.add_noise(img, "W", 8.0, seed=123)
    b = observer_noise.add_noise(img, "W", 8.0, seed=123)
    c = observer_noise.add_noise(img, "W", 8.0, seed=124)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_noise_kind_whitens():
    rng = np.random.default_rng(0)
    img = (rng.normal(128, 20, (32, 32))).clip(0, 255).astype(np.uint8)
    out = observer_noise.add_noise(img, "W", 12.0, seed=7)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        observer_noise.add_noise(np.zeros((8, 8), np.uint8), "ZZZ", 1.0, 0)
