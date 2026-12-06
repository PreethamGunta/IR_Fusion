import numpy as np
import pytest

from ebudget import dprime


def _blob(L=64, A=20.0, s=3.0):
    yy, xx = np.mgrid[0:L, 0:L]
    c = L // 2
    return A * np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * s * s))


def _img(H=256, W=256, A=20.0, s=3.0, sigma=5.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W // 2, H // 2
    blob = A * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    img = blob + rng.normal(0, sigma, (H, W))
    box = (cx - 10.0, cy - 10.0, cx + 10.0, cy + 10.0)
    return img, box, blob


def test_known_psd_and_patch_estimate():
    L = 64
    blob = _blob(L)
    N = np.full((L, L), 25.0)
    N[0, 0] = 0.0
    S2 = dprime.periodogram(blob, np.ones((L, L)))
    dpw, dnpw = dprime.dprime_from_spectra(S2, N)
    expect = np.sqrt(np.sum((blob - blob.mean()) ** 2)) / 5.0
    assert abs(dpw / expect - 1) < 0.03
    assert abs(dnpw / expect - 1) < 0.03

    est = []
    for seed in range(20):
        img, box, _ = _img(seed=seed)
        est.append(dprime.dprime_obs(img, box, [])["d_npw"])
    assert abs(np.mean(est) / (np.sqrt(np.sum(blob ** 2)) / 5.0) - 1) < 0.10


def test_stripes_are_nonprewhitened():
    H = W = 256
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:H, 0:W]
    blob = 20 * np.exp(-((xx - 128) ** 2 + (yy - 128) ** 2) / (2 * 4 ** 2))
    img = blob + rng.normal(0, 5, W)[None, :] * np.ones((H, 1))
    box = (118.0, 118.0, 138.0, 138.0)
    d = dprime.dprime_obs(img, box, [])
    assert d["d_pw"] / d["d_npw"] > 3
    sig = dprime._signal(img, box, [])
    L = sig["g"]["L"]
    N = np.full((L, L), 25.0)
    N[0, :] = 25.0 * L
    N[0, 0] = 0.0
    apw, anpw = dprime.dprime_from_spectra(sig["S2"], N)
    assert apw / anpw > 3


def test_agc_robustness():
    img, box, _ = _img()
    base = dprime.dprime_obs(img, box, [])
    basef = dprime.dprime_fast(img, box, [])
    for a, b in ((0.5, -20.0), (2.0, 30.0)):
        d = dprime.dprime_obs(a * img + b, box, [])
        f = dprime.dprime_fast(a * img + b, box, [])
        assert abs(d["d_npw"] / base["d_npw"] - 1) < 0.01
        assert abs(d["d_pw"] / base["d_pw"] - 1) < 0.01
        assert abs(f[0] / basef[0] - 1) < 0.01


def test_flip_invariance():
    H = W = 256
    img, box, _ = _img(H, W)
    base = dprime.dprime_obs(img, box, [])
    fbox = (W - box[2], box[1], W - box[0], box[3])
    d = dprime.dprime_obs(np.fliplr(img), fbox, [])
    assert abs(d["d_npw"] - base["d_npw"]) < 1e-9
    vbox = (box[0], H - box[3], box[2], H - box[1])
    e = dprime.dprime_obs(np.flipud(img), vbox, [])
    assert abs(e["d_npw"] - base["d_npw"]) < 1e-9


def test_bitwise_determinism():
    img, box, _ = _img()
    a = dprime.dprime_obs(img, box, [])
    b = dprime.dprime_obs(img, box, [])
    assert a == b
    assert dprime.dprime_fast(img, box, []) == dprime.dprime_fast(img, box, [])


def test_dark_blob_mirror():
    H = W = 256
    bright, box, blob = _img(A=60.0, sigma=2.0)
    dark = bright - 2 * blob
    db = dprime.dprime_obs(bright, box, [])
    dd = dprime.dprime_obs(dark, box, [])
    assert dd["signed_contrast"] < 0
    assert abs(dd["d_npw"] / db["d_npw"] - 1) < 0.01


def test_fast_correlates_with_obs():
    rng = np.random.default_rng(7)
    H = W = 192
    ys, xs = [], []
    for i in range(200):
        yy, xx = np.mgrid[0:H, 0:W]
        cx = int(rng.integers(40, W - 40))
        cy = int(rng.integers(40, H - 40))
        s = float(rng.uniform(2, 5))
        amp = float(rng.uniform(10, 30))
        img = amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
        kind = rng.integers(0, 2)
        if kind:
            img = img + rng.normal(0, 5, W)[None, :] * np.ones((H, 1))
        else:
            img = img + rng.normal(0, 5, (H, W))
        box = (cx - 10, cy - 10, cx + 10, cy + 10)
        d = dprime.dprime_obs(img, box, [])
        f = dprime.dprime_fast(img, box, [])
        xs.append(f[0])
        ys.append(d["d_npw"])
    from scipy.stats import spearmanr
    rho = spearmanr(xs, ys).statistic
    assert rho > 0.8


def test_ring_excludes_neighbours():
    L = 64
    box = (20.0, 20.0, 40.0, 40.0)
    other = (50.0, 20.0, 64.0, 40.0)
    ring = dprime.ring_mask(L, box, [other])
    yy, xx = np.mgrid[0:L, 0:L]
    inside_other = (xx >= other[0]) & (xx < other[2]) & (yy >= other[1]) & (yy < other[3])
    assert not (ring & inside_other).any()


def test_ref_identity_and_netd():
    img, box, _ = _img(seed=3)
    img8 = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    ident = dprime.dprime_ref(img8, "identity", 0, 0, box, [], R=2)
    assert np.isfinite(ident["d_npw"]) and ident["d_npw"] > 0
    netd = dprime.dprime_ref(img8, "D1_netd", 5, 123, box, [], R=2)
    assert netd["d_npw"] < ident["d_npw"]
