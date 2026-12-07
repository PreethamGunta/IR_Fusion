import numpy as np

from ebudget import erasure


def test_control1_ok_threshold():
    assert erasure.control1_ok(0.01)
    assert not erasure.control1_ok(0.03)


def test_ef():
    assert abs(erasure.ef(0.5, 0.25) - 0.5) < 1e-12
    assert np.isnan(erasure.ef(0.0, 0.0))


def test_erase_returns_same_shape_and_perturbs():
    rng = np.random.default_rng(0)
    img = (rng.normal(30, 5, (64, 64))).clip(0, 255).astype(np.uint8)
    img[28:36, 28:36] = 200
    box = [28, 28, 36, 36]
    out = erasure.erase_boxes(img, [box], 0)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out[28:36, 28:36], img[28:36, 28:36])


def test_transplant_fill_same_shape():
    rng = np.random.default_rng(0)
    img = (rng.normal(100, 10, (96, 96))).clip(0, 255).astype(np.uint8)
    box = [16, 16, 32, 32]
    out = erasure.transplant_fill(img, box, row_span=1, feather=2, seed=0)
    assert out.shape == img.shape and out.dtype == np.uint8
