import numpy as np

from ebudget import twoafc


def test_erase_only_changes_masked_region():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(100, 20, (120, 160)), 0, 255).astype(np.uint8)
    box = (50, 40, 90, 80)
    out = twoafc.erase(img, [box], seed=1)
    mask = np.zeros(img.shape, bool)
    mask[40:80, 50:90] = True
    far = ~mask
    assert np.array_equal(out[far], img[far])
    assert not np.array_equal(out[mask], img[mask])


def test_fit_dstar_recovers_simulated():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import fit_dstar

    ld, y, iid = fit_dstar._synthetic(40000, seed=4)
    fit = fit_dstar._fit_estimator(ld, y, iid, n_boot=50, seed=0)
    assert fit["status"] == "ok"
    assert abs(fit["d_star"] / 2.8 - 1) < 0.10


def test_fallback_when_no_slope():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import fit_dstar

    rng = np.random.default_rng(5)
    ld = rng.normal(0, 1, 2000)
    y = (rng.random(2000) < 0.5).astype(float)
    iid = rng.integers(0, 100, 2000)
    fit = fit_dstar._fit_estimator(ld, y, iid, n_boot=50, seed=0)
    assert fit["status"] == "fallback"
    assert fit["d_star"] == 2.5
