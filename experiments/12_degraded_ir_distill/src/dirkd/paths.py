"""Path resolution derived from the repository root (never hardcoded).

Environment variables (``DV_ROOT``, ``HANDOFF``) override the defaults; the
defaults are computed from this file's location so a moved clone keeps working.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import EXP, REPO, EXP09

CONFIGS = EXP / "configs"
RUNS = EXP / "runs"
RESULTS = EXP / "results"
REFS = EXP / "refs"
LOGS = EXP / "logs"


def dv_root() -> Path:
    return Path(os.environ.get(
        "DV_ROOT", str(EXP09 / "data" / "dronevehicle_v2" / "yolo"))).resolve()


def handoff() -> Path:
    return Path(os.environ.get(
        "HANDOFF", str(Path(REPO).parent / "thermalchain_handoff"))).resolve()


def node2_handoff() -> Path:
    return handoff() / "node2"


def node1_handoff() -> Path:
    return handoff() / "node1"


def data_yaml(name: str = "dv_ir") -> Path:
    return CONFIGS / f"{name}.yaml"


def run_dir(name: str) -> Path:
    return RUNS / name


def ref_e00() -> Path:
    return REFS / "e00_ir" / "weights" / "best.pt"


def ref_e14() -> Path:
    return REFS / "e14_v2_100ep" / "weights" / "best.pt"


def ref_e30() -> Path:
    return REFS / "e30_v2_100ep" / "weights" / "best.pt"


def dual_ir_teacher() -> Path:
    """Node 1's capacity-matched dual-IR E14 (handed off under $HANDOFF/node1)."""
    return node1_handoff() / "dual_ir_e14" / "weights" / "best.pt"


def timing() -> dict:
    p = LOGS / "timing.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def r_factor() -> float | None:
    data = timing()
    value = data.get("r")
    if value is None:
        value = (data.get("timing") or {}).get("r")
    return float(value) if value is not None else None
