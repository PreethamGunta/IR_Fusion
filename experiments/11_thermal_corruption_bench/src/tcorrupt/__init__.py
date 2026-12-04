"""ThermalChain corruption API (v1.0).

Node 2 imports only this module.  The public surface is::

    API_VERSION, FAMILIES, STAGES, SEEN, HELDOUT, BOX_AWARE, SEVERITIES
    PARAMS_SHA, SPLIT_SHA, PARAMS_BASE
    seed_for(base, *parts)
    corrupt(img, family, severity, seed, boxes_xyxy=None)
    sample_train_spec(rng, families=SEEN, p_clean=0.5, max_chain=1)
    apply_chain(img, spec, seed, boxes_xyxy=None)
    eval_spec(stem, protocol)

Determinism: every draw comes from ``np.random.default_rng(seed)``; the Python,
NumPy-global and torch RNGs are never touched.
"""
from __future__ import annotations

import numpy as np

from . import ops_atmos, ops_geom, ops_optics, ops_proc, ops_scene, ops_sensor
from . import ops_transport
from ._util import agc, as_gray, finish
from .registry import (API_VERSION, BOX_AWARE, FAMILIES, HELDOUT, PARAMS,
                       PARAMS_BASE, PARAMS_SHA, SEEN, SEVERITIES, SPLIT_SHA,
                       STAGES, params_for, seed_for)

__all__ = [
    "API_VERSION", "FAMILIES", "STAGES", "SEEN", "HELDOUT", "BOX_AWARE",
    "SEVERITIES", "PARAMS_SHA", "SPLIT_SHA", "PARAMS_BASE", "seed_for",
    "corrupt", "apply_chain", "sample_train_spec", "eval_spec",
]

_AUTO_D1 = {"S1_lowcontrast", "A1_fog", "S2_crossover"}
_PROCESS = {"P1_agc", "P2_hotsource"}
_RAIN_CHAIN = {"A1_fog", "S1_lowcontrast", "O3_biasfield"}


def _severity_map(spec) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in spec:
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            raise ValueError(f"bad spec item {item!r}")
        fam, sev = item
        if fam not in FAMILIES:
            raise ValueError(f"unknown family {fam!r}")
        sev = int(sev)
        if sev not in SEVERITIES:
            raise ValueError(f"severity {sev!r} not in {SEVERITIES}")
        out.setdefault(str(fam), sev)
    return out


def _rng(seed: int, family: str, severity: int) -> np.random.Generator:
    return np.random.default_rng(seed_for(int(seed), family, int(severity)))


def apply_chain(img, spec, seed, boxes_xyxy=None) -> np.ndarray:
    """Apply a corruption chain in the canonical photon-path order."""
    spec = list(spec or [])
    if not spec:
        return np.array(img, copy=True)

    sev = _severity_map(spec)
    fams = set(sev)
    if "S2_crossover" in fams and boxes_xyxy is None:
        raise ValueError("S2_crossover is box-aware: boxes_xyxy is required")

    gray, layout = as_gray(img)
    out = gray
    order = PARAMS["order"]
    rain_chain = fams == _RAIN_CHAIN

    # --- scene -----------------------------------------------------------
    for fam in order["scene"]:
        if fam in sev:
            s = sev[fam]
            if fam == "S1_lowcontrast":
                out = ops_scene.S1_lowcontrast(out, params_for(fam, s))
            elif fam == "S2_crossover":
                out = ops_scene.S2_crossover(out, params_for(fam, s),
                                             boxes_xyxy=boxes_xyxy,
                                             rng=_rng(seed, fam, s))

    # --- atmosphere ------------------------------------------------------
    for fam in order["atmosphere"]:
        if fam in sev:
            s = sev[fam]
            out = ops_atmos.A1_fog(
                out, float(params_for(fam, s)),
                path_radiance=float(PARAMS["families"][fam]["path_radiance_dn"]),
                rng=_rng(seed, fam, s), rain=rain_chain)

    # --- geometry --------------------------------------------------------
    for fam in order["geometry"]:
        if fam in sev:
            out = ops_geom.G1_altitude(out, float(params_for(fam, sev[fam])))

    # --- optics ----------------------------------------------------------
    for fam in order["optics"]:
        if fam not in sev:
            continue
        s = sev[fam]
        p = params_for(fam, s)
        if fam == "O1_defocus":
            out = ops_optics.O1_defocus(
                out, float(p),
                gaussian_sigma=float(PARAMS["families"][fam]["gaussian_sigma"]))
        elif fam == "O2_inertia":
            out = ops_optics.O2_inertia(out, float(p), rng=_rng(seed, fam, s))
        elif fam == "O3_biasfield":
            out = ops_optics.O3_biasfield(
                out, float(p[0]), float(p[1]), rng=_rng(seed, fam, s),
                lens_drops=rain_chain)

    # --- detector --------------------------------------------------------
    auto_d1 = bool(fams & _AUTO_D1) and "D1_netd" not in fams
    for fam in order["detector"]:
        if fam in sev:
            s = sev[fam]
            p = params_for(fam, s)
            if fam == "D3_pixelfpn":
                out = ops_sensor.D3_pixelfpn(out, float(p[0]), float(p[1]),
                                             severity=s)
            elif fam == "D2_stripes":
                out = ops_sensor.D2_stripes(
                    out, float(p[0]), float(p[1]), rng=_rng(seed, fam, s),
                    row_sigma_fraction=float(
                        PARAMS["families"][fam]["row_sigma_fraction_of_column"]))
            elif fam == "D1_netd":
                out = ops_sensor.D1_netd(out, float(p), rng=_rng(seed, fam, s))
            elif fam == "D4_defects":
                out = ops_sensor.D4_defects(out, float(p[0]), int(p[1]),
                                            rng=_rng(seed, fam, s))
        elif fam == "D1_netd" and auto_d1:
            a = int(PARAMS["auto_d1_severity"])
            out = ops_sensor.D1_netd(out, float(params_for("D1_netd", a)),
                                     rng=_rng(seed, "D1_netd", a))

    # --- processing ------------------------------------------------------
    do_agc = bool(fams & (_AUTO_D1 | _PROCESS))
    if do_agc:
        out = agc(out)
    for fam in order["processing"]:
        if fam not in sev:
            continue
        s = sev[fam]
        p = params_for(fam, s)
        if fam == "P2_hotsource":
            out = ops_proc.P2_hotsource(out, float(p[0]), int(p[1]))
        elif fam == "P1_agc":
            out = ops_proc.P1_agc(out, float(p[0]), float(p[1]),
                                  rng=_rng(seed, fam, s))

    # --- transport -------------------------------------------------------
    for fam in order["transport"]:
        if fam not in sev:
            continue
        s = sev[fam]
        p = params_for(fam, s)
        if fam == "T2_h264":
            out = ops_transport.T2_h264(
                out, int(p), preset=str(PARAMS["families"][fam]["preset"]))
        elif fam == "T1_jpeg":
            out = ops_transport.T1_jpeg(out, int(p))

    return finish(out, layout)


def corrupt(img, family, severity, seed, boxes_xyxy=None) -> np.ndarray:
    """Pure single-operator corruption (never mutates ``img``)."""
    return apply_chain(img, [(family, severity)], seed, boxes_xyxy=boxes_xyxy)


def sample_train_spec(rng, families=SEEN, p_clean: float = 0.5,
                      max_chain: int = 1) -> list[tuple[str, int]]:
    """Training-time spec: clean, one operator, or a short compound chain."""
    fams = tuple(families)
    if not fams:
        return []
    if float(rng.random()) < float(p_clean):
        return []
    if int(max_chain) <= 1:
        fam = fams[int(rng.integers(0, len(fams)))]
        return [(str(fam), int(rng.integers(1, 6)))]
    n = int(rng.integers(2, min(3, len(fams)) + 1))
    idx = rng.choice(len(fams), size=n, replace=False)
    return [(str(fams[int(i)]), int(rng.integers(1, 6))) for i in idx]


def eval_spec(stem: str, protocol: str) -> list[tuple[str, int]]:
    """Deterministic per-image spec for a single condition.

    Multi-condition protocols (``full``, ``sev135``) must be enumerated by the
    harness; calling this function with them raises.
    """
    p = str(protocol)
    if p == "clean":
        return []
    if p.startswith("fam:"):
        parts = p.split(":")
        if len(parts) != 4 or parts[2] != "sev":
            raise ValueError(f"bad condition {p!r}")
        fam, sev = parts[1], int(parts[3])
        if fam not in FAMILIES:
            raise ValueError(f"unknown family {fam!r}")
        return [(fam, sev)]
    if p == "mixed_seen_val":
        rng = np.random.default_rng(seed_for(PARAMS_BASE, "mixed_seen_val", stem))
        if float(rng.random()) < 0.25:
            return []
        fam = SEEN[int(rng.integers(0, len(SEEN)))]
        return [(fam, int(rng.integers(1, 6)))]
    if p.startswith("chain:"):
        parts = p.split(":")
        if len(parts) < 2:
            raise ValueError(f"bad chain {p!r}")
        cid = parts[1]
        chains = PARAMS.get("chains", {})
        if cid not in chains:
            raise ValueError(f"unknown chain {cid!r}")
        fams = list(chains[cid])
        if len(parts) >= 4 and parts[2] == "sev":
            k = int(parts[3])
            return [(f, k) for f in fams]
        rng = np.random.default_rng(seed_for(PARAMS_BASE, "chain", cid, stem))
        return [(f, int(rng.integers(1, 6))) for f in fams]
    raise ValueError(
        f"protocol {p!r} is multi-condition or unknown; enumerate conditions "
        "in the harness (full/sev135) or use clean/fam:/mixed_seen_val/chain:")
