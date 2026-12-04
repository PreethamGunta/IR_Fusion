"""Single import point for node 1's ``tcorrupt`` contract (API v1.0).

Contract (frozen by node 1; see experiments/11.../src/tcorrupt/API_FROZEN)::

    FAMILIES, SEEN, HELDOUT, BOX_AWARE, SEVERITIES
    PARAMS_SHA, SPLIT_SHA, PARAMS_BASE, API_VERSION
    seed_for(base, *parts) -> int
    corrupt(img, family, severity, seed, boxes_xyxy=None) -> np.ndarray
    sample_train_spec(rng, families=SEEN, p_clean=0.5, max_chain=1) -> spec
    apply_chain(img, spec, seed, boxes_xyxy=None) -> np.ndarray
    eval_spec(stem, protocol) -> spec

Resolution order
----------------
1. ``DIRKD_TCORRUPT=stub`` forces the local stub (logged loudly).
2. Otherwise the real ``tcorrupt`` package is imported from experiment 11.
   ``API_VERSION`` must be ``"1.0"``. ``API_FROZEN`` is checked when present;
   its absence is reported (the contract is then "real ops, pre-freeze").
3. If the real package cannot be imported and the stub was not requested, we
   raise -- silently training against a stub would make every number invalid.

Never write corrupted pixels to disk. Every function here is pure.
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

from . import EXP11, REPO

_STUB_FLAG = os.environ.get("DIRKD_TCORRUPT", "").strip().lower() == "stub"
_TBENCH_SRC = EXP11 / "src"


def _load_real():
    if not _TBENCH_SRC.is_dir():
        return None
    p = str(_TBENCH_SRC)
    if p not in sys.path:
        sys.path.insert(0, p)
    try:
        import tcorrupt as tc  # noqa: WPS433 (deliberate runtime import)
    except Exception:
        return None
    if str(getattr(tc, "API_VERSION", "")) != "1.0":
        raise RuntimeError(
            f"tcorrupt API_VERSION={getattr(tc, 'API_VERSION', None)!r}; "
            "dirkd only speaks API 1.0")
    names = ("FAMILIES", "SEEN", "HELDOUT", "BOX_AWARE", "SEVERITIES",
             "PARAMS_SHA", "SPLIT_SHA", "PARAMS_BASE", "API_VERSION",
             "seed_for", "corrupt", "apply_chain", "sample_train_spec",
             "eval_spec")
    missing = [n for n in names if not hasattr(tc, n)]
    if missing:
        raise RuntimeError(f"tcorrupt is missing {missing}; contract v1.0 broken")
    return {n: getattr(tc, n) for n in names}


def _load_stub():
    """Local fallback used only before the day-2 freeze (or for CPU tests)."""
    import cv2

    FAMILIES = (
        "S1_lowcontrast", "S2_crossover", "A1_fog", "G1_altitude", "O1_defocus",
        "O2_inertia", "O3_biasfield", "D1_netd", "D2_stripes", "D3_pixelfpn",
        "D4_defects", "P1_agc", "P2_hotsource", "T1_jpeg", "T2_h264",
    )
    SEEN = ("S1_lowcontrast", "O1_defocus", "O3_biasfield", "D1_netd",
            "D2_stripes", "P1_agc", "T1_jpeg")
    HELDOUT = ("S2_crossover", "A1_fog", "G1_altitude", "O2_inertia",
               "D3_pixelfpn", "D4_defects", "P2_hotsource", "T2_h264")
    BOX_AWARE = ("S2_crossover",)
    SEVERITIES = (1, 2, 3, 4, 5)
    PARAMS_BASE = 20260101
    API_VERSION = "1.0"
    SPLIT_SHA = "stub-" + str(zlib.crc32(
        json.dumps([list(FAMILIES), list(SEEN), list(HELDOUT)]).encode()))
    PARAMS_SHA = "stub"

    def seed_for(base, *parts):
        s = "|".join(map(str, parts))
        return int((int(base) + zlib.crc32(s.encode())) % (2 ** 32))

    def _finish(gray, layout):
        u8 = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
        if layout == "3d":
            return np.repeat(u8[..., None], 3, axis=2)
        return u8

    def apply_chain(img, spec, seed, boxes_xyxy=None):
        a = np.asarray(img)
        if a.ndim == 2:
            gray, layout = a.astype(np.float32, copy=True), "2d"
        elif a.ndim == 3 and a.shape[2] == 3:
            gray, layout = a[..., 0].astype(np.float32, copy=True), "3d"
        else:
            raise ValueError(f"expected HxW or HxWx3, got {a.shape}")
        out = gray
        for fam, sev in (spec or []):
            rng = np.random.default_rng(seed_for(seed, fam, int(sev)))
            if fam == "D1_netd":
                out = out + rng.normal(0.0, 3.0 * float(sev), size=out.shape).astype(np.float32)
            elif fam == "O1_defocus":
                k = max(1, int(sev))
                out = cv2.GaussianBlur(out, (2 * k + 1, 2 * k + 1), 0)
            elif fam == "S1_lowcontrast":
                m = float(out.mean())
                out = m + (out - m) * max(0.05, 1.0 - 0.18 * float(sev))
            # everything else: identity (stub only)
        return _finish(out, layout)

    def corrupt(img, family, severity, seed, boxes_xyxy=None):
        return apply_chain(img, [(family, int(severity))], seed, boxes_xyxy=boxes_xyxy)

    def sample_train_spec(rng, families=SEEN, p_clean=0.5, max_chain=1):
        fams = tuple(families)
        if not fams or float(rng.random()) < float(p_clean):
            return []
        fam = fams[int(rng.integers(0, len(fams)))]
        return [(str(fam), int(rng.integers(1, 6)))]

    def eval_spec(stem, protocol):
        p = str(protocol)
        if p == "clean":
            return []
        if p == "mixed_seen_val":
            rng = np.random.default_rng(seed_for(PARAMS_BASE, "mixed_seen_val", stem))
            if float(rng.random()) < 0.25:
                return []
            fam = SEEN[int(rng.integers(0, len(SEEN)))]
            return [(fam, int(rng.integers(1, 6)))]
        if p.startswith("fam:"):
            parts = p.split(":")
            return [(parts[1], int(parts[3]))]
        raise ValueError(f"stub eval_spec does not enumerate {p!r}")

    return {
        "FAMILIES": FAMILIES, "SEEN": SEEN, "HELDOUT": HELDOUT,
        "BOX_AWARE": BOX_AWARE, "SEVERITIES": SEVERITIES,
        "PARAMS_SHA": PARAMS_SHA, "SPLIT_SHA": SPLIT_SHA,
        "PARAMS_BASE": PARAMS_BASE, "API_VERSION": API_VERSION,
        "seed_for": seed_for, "corrupt": corrupt, "apply_chain": apply_chain,
        "sample_train_spec": sample_train_spec, "eval_spec": eval_spec,
    }


def _frozen() -> bool:
    return (_TBENCH_SRC / "tcorrupt" / "API_FROZEN").exists()


_real = None if _STUB_FLAG else _load_real()
if _real is not None:
    _src = _real
    IS_STUB = False
    SOURCE = "tcorrupt/real"
    API_FROZEN = _frozen()
else:
    if not _STUB_FLAG:
        raise ImportError(
            "tcorrupt is unavailable and DIRKD_TCORRUPT=stub was not set. "
            "Refusing to train against an implicit stub.")
    _src = _load_stub()
    IS_STUB = True
    SOURCE = "tcorrupt/stub"
    API_FROZEN = False
    import logging
    logging.getLogger("dirkd").warning(
        "[dirkd] DIRKD_TCORRUPT=stub: using the local corruption stub. "
        "Runs against the stub are NEVER reported.")

FAMILIES = tuple(_src["FAMILIES"])
SEEN = tuple(_src["SEEN"])
HELDOUT = tuple(_src["HELDOUT"])
BOX_AWARE = tuple(_src["BOX_AWARE"])
SEVERITIES = tuple(int(s) for s in _src["SEVERITIES"])
PARAMS_SHA = str(_src["PARAMS_SHA"])
SPLIT_SHA = str(_src["SPLIT_SHA"])
PARAMS_BASE = int(_src["PARAMS_BASE"])
API_VERSION = str(_src["API_VERSION"])
seed_for = _src["seed_for"]
corrupt = _src["corrupt"]
apply_chain = _src["apply_chain"]
sample_train_spec = _src["sample_train_spec"]
eval_spec = _src["eval_spec"]

assert API_VERSION == "1.0", f"unexpected tcorrupt API {API_VERSION}"


def describe() -> dict:
    """Provenance record embedded in every ``ref_meta.json``."""
    return {
        "source": SOURCE, "api_version": API_VERSION,
        "api_frozen": bool(API_FROZEN), "params_sha": PARAMS_SHA,
        "split_sha": SPLIT_SHA, "is_stub": bool(IS_STUB),
        "seen": list(SEEN), "heldout": list(HELDOUT),
    }


def pixel_boxes(label: dict) -> list[list[float]] | None:
    """GT boxes of a freshly loaded label as pixel xyxy in ``label['img']``.

    ``label['bboxes']`` is normalized xywh at this point in the pipeline.
    Returns ``None`` when there are no boxes.
    """
    b = label.get("bboxes")
    if b is None or len(b) == 0:
        return None
    h, w = label["img"].shape[:2]
    arr = np.asarray(b, dtype=np.float64).reshape(-1, 4).copy()
    xyxy = np.empty_like(arr)
    xyxy[:, 0] = (arr[:, 0] - arr[:, 2] / 2.0) * w
    xyxy[:, 1] = (arr[:, 1] - arr[:, 3] / 2.0) * h
    xyxy[:, 2] = (arr[:, 0] + arr[:, 2] / 2.0) * w
    xyxy[:, 3] = (arr[:, 1] + arr[:, 3] / 2.0) * h
    return xyxy.tolist()


__all__ = [
    "FAMILIES", "SEEN", "HELDOUT", "BOX_AWARE", "SEVERITIES", "PARAMS_SHA",
    "SPLIT_SHA", "PARAMS_BASE", "API_VERSION", "seed_for", "corrupt",
    "apply_chain", "sample_train_spec", "eval_spec", "describe", "pixel_boxes",
    "IS_STUB", "SOURCE", "API_FROZEN",
]
