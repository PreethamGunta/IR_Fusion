"""Contract tests for tcorrupt (node 1 owns this file).

Run inside a SLURM allocation (CPU is fine):
    $PY -m pytest experiments/11_thermal_corruption_bench/tests/test_tcorrupt.py -q
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402
from tcorrupt.calibrate import measure  # noqa: E402


def synthetic(h: int = 256, w: int = 320, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 90 + 40 * np.sin(xx / 17.0) + 25 * np.cos(yy / 23.0)
    base += rng.normal(0, 3, size=(h, w))
    img = np.clip(base, 0, 255).astype(np.uint8)
    # A bright body for the box-aware operator.
    img[h // 3:h // 2, w // 3:w // 2] = 230
    return img


BOXES = [(100.0, 85.0, 160.0, 128.0)]  # matches the bright body at 256x320


@pytest.mark.parametrize("family", tc.FAMILIES)
def test_deterministic_and_immutable(family):
    img = synthetic(192, 256)
    before = img.copy()
    boxes = BOXES if family in tc.BOX_AWARE else None
    a = tc.corrupt(img, family, 3, 1234, boxes_xyxy=boxes)
    b = tc.corrupt(img, family, 3, 1234, boxes_xyxy=boxes)
    assert np.array_equal(a, b), f"{family} is not deterministic"
    assert np.array_equal(img, before), f"{family} mutated its input"
    assert a.shape == img.shape and a.dtype == np.uint8


def test_no_global_rng(monkeypatch):
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        import torch
        torch_state = torch.get_rng_state().clone()
    except Exception:
        torch = None
        torch_state = None
    img = synthetic(64, 80)
    rng = np.random.default_rng(0)
    for i in range(1000):
        spec = tc.sample_train_spec(rng, max_chain=2)
        fam = tc.FAMILIES[i % len(tc.FAMILIES)]
        boxes = BOXES if fam in tc.BOX_AWARE else None
        tc.apply_chain(img, spec or [(fam, 3)], i, boxes_xyxy=boxes)
    assert random.getstate() == py_state, "python random state changed"
    cur = np.random.get_state()
    assert cur[0] == np_state[0] and np.array_equal(cur[1], np_state[1]) \
        and cur[2:] == np_state[2:], "numpy global state changed"
    if torch is not None:
        assert torch.equal(torch.get_rng_state(), torch_state), "torch RNG changed"


@pytest.mark.parametrize("shape", [(96, 128), (96, 128, 3)])
def test_shape_dtype_and_replication(shape):
    img = synthetic(96, 128)
    if len(shape) == 3:
        img = np.repeat(img[..., None], 3, axis=2)
    for family in ("D1_netd", "O1_defocus", "T1_jpeg"):
        out = tc.corrupt(img, family, 2, 7)
        assert out.shape == shape and out.dtype == np.uint8
        if len(shape) == 3:
            assert np.array_equal(out[..., 0], out[..., 1])
            assert np.array_equal(out[..., 0], out[..., 2])


def test_box_aware_requires_boxes():
    with pytest.raises(ValueError):
        tc.corrupt(synthetic(96, 128), "S2_crossover", 2, 0)


def test_geometry_size_preserved():
    img = synthetic(96, 128)
    out = tc.corrupt(img, "G1_altitude", 5, 0)
    assert out.shape == img.shape


def test_monotone_severity():
    """Every family must move monotonically with severity on one descriptor.

    Most families are checked with hf_retention or global contrast (either
    direction is accepted: noise and defects add high frequency, optics remove
    it).  S2 is checked with the signed body-vs-ring contrast, because thermal
    crossover passes through zero and inverts.

    Transport codecs are the exception: at low JPEG/H.264 quality the 8x8 block
    grid adds high-frequency energy, so Laplacian variance is not monotone even
    though the image is getting worse.  SSIM is monotone there and is accepted
    as the degradation descriptor (PSNR is non-monotone for T2 at L4).
    """
    img = synthetic(256, 320)
    for family in tc.FAMILIES:
        vals, hfs, ssims = [], [], []
        for sev in tc.SEVERITIES:
            boxes = BOXES if family in tc.BOX_AWARE else None
            out = tc.corrupt(img, family, sev, 99, boxes_xyxy=boxes)
            if family in tc.BOX_AWARE:
                x1, y1, x2, y2 = (int(v) for v in BOXES[0])
                body = out[y1 + 2:y2 - 2, x1 + 2:x2 - 2].astype(float).mean()
                ring = np.concatenate([
                    out[max(0, y1 - 8):y1, x1:x2].ravel(),
                    out[y2:min(out.shape[0], y2 + 8), x1:x2].ravel(),
                ]).astype(float).mean()
                vals.append(body - ring)
            else:
                m = measure(img, out)
                vals.append(m["hf_retention"])
                hfs.append(m["ctr"])
                ssims.append(m["ssim"])
        arr = np.asarray(vals, dtype=float)
        diffs = np.diff(arr)
        tol = 1e-3 * max(1.0, float(np.nanmax(np.abs(arr))))
        mono = (np.all(diffs <= tol) or np.all(diffs >= -tol))
        if family not in tc.BOX_AWARE:
            harr = np.asarray(hfs, dtype=float)
            hd = np.diff(harr)
            ht = 1e-3 * max(1.0, float(np.nanmax(np.abs(harr))))
            mono = mono or np.all(hd <= ht) or np.all(hd >= -ht)
            sarr = np.asarray(ssims, dtype=float)
            sd = np.diff(sarr)
            st = 1e-3 * max(1.0, float(np.nanmax(np.abs(sarr))))
            mono = mono or np.all(sd <= st) or np.all(sd >= -st)
        assert mono, f"{family} not monotone: {arr.tolist()} / hf {hfs} / ssim {ssims}"


def test_speed_budget():
    """SEEN operators: <=15 ms/frame at 640x512 on one core."""
    img = np.clip(np.random.default_rng(0).normal(128, 40, (512, 640)), 0, 255)
    img = img.astype(np.uint8)
    for family in tc.SEEN:
        tc.corrupt(img, family, 3, 0)  # warm caches
        t0 = time.perf_counter()
        for i in range(50):
            tc.corrupt(img, family, 3, i)
        dt = (time.perf_counter() - t0) / 50.0
        assert dt <= 0.015, f"{family}: {dt * 1e3:.1f} ms/frame > 15 ms"
    # T2 is held-out and gets a looser budget.
    tc.corrupt(img, "T2_h264", 3, 0)
    t0 = time.perf_counter()
    for i in range(5):
        tc.corrupt(img, "T2_h264", 3, i)
    dt = (time.perf_counter() - t0) / 5.0
    assert dt <= 0.060, f"T2_h264: {dt * 1e3:.1f} ms/frame > 60 ms"


def test_eval_spec_stable_across_processes():
    code = (
        "import json,sys;"
        f"sys.path.insert(0,{str(EXP / 'src')!r});"
        "import tcorrupt as tc;"
        "print(json.dumps([tc.eval_spec('00042.jpg',p) for p in "
        "['clean','mixed_seen_val','chain:foggy_dawn','fam:D1_netd:sev:3']]))"
    )
    outs = [subprocess.check_output([sys.executable, "-c", code], text=True)
            for _ in range(2)]
    assert outs[0] == outs[1]


def test_params_sha_is_file_bytes():
    raw = tc.registry.PARAMS_PATH.read_bytes()
    assert tc.PARAMS_SHA == hashlib.sha256(raw).hexdigest()
    assert tc.PARAMS_SHA != hashlib.sha256(raw + b"\n# change").hexdigest()


def test_api_identity_and_split_sha():
    assert tc.API_VERSION == "1.0"
    assert len(tc.FAMILIES) == 15
    assert set(tc.SEEN) | set(tc.HELDOUT) == set(tc.FAMILIES)
    assert not (set(tc.SEEN) & set(tc.HELDOUT))
    canon = json.dumps([list(tc.FAMILIES), list(tc.SEEN), list(tc.HELDOUT)],
                       separators=(",", ":"))
    assert tc.SPLIT_SHA == hashlib.sha256(canon.encode()).hexdigest()


def test_apply_chain_order_and_clean_identity():
    img = synthetic(96, 128)
    assert np.array_equal(tc.apply_chain(img, [], 0), img)
    spec = [("T1_jpeg", 3), ("D1_netd", 2)]
    a = tc.apply_chain(img, spec, 5)
    b = tc.apply_chain(img, list(reversed(spec)), 5)
    assert np.array_equal(a, b), "apply_chain must be order-canonical"
