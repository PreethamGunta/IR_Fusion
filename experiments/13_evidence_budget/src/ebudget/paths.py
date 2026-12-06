"""Path helpers for experiment 13 (evidence budget).

Everything is derived from this file's location; no machine path is hard-coded.
Environment variables may override the dataset/handoff roots.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
EXP11 = REPO / "experiments" / "11_thermal_corruption_bench"
EXP12 = REPO / "experiments" / "12_degraded_ir_distill"
EXP14 = REPO / "experiments" / "14_evidence_gated_labels"
EXP15 = REPO / "experiments" / "15_evidence_budget_arms"
EXP16 = REPO / "experiments" / "16_evidence_budget_ext"

for _p in (str(EXP11 / "src"), str(EXP09 / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


def dv_root() -> Path:
    v = os.environ.get("DV_ROOT")
    if v:
        return Path(v)
    return EXP09 / "data" / "dronevehicle_v2" / "yolo"


def gt_path(split: str) -> Path:
    return EXP09 / "results" / "gt" / f"dv_v2_ir_{split}.json"


def share_root() -> Path | None:
    v = os.environ.get("SHARE")
    if v:
        return Path(v)
    env = _read_env_file(EXP11 / "logs" / "node.env")
    if env.get("SHARE"):
        return Path(env["SHARE"])
    return None


def locked_params() -> dict | None:
    import json

    p = EXP11 / "params" / "LOCKED_v1.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def require_locked_params() -> dict:
    import tcorrupt as tc

    lock = locked_params()
    if lock is None:
        print("BLOCKED: params not locked (LOCKED_v1.json missing)")
        raise SystemExit(4)
    if lock.get("params_sha") != tc.PARAMS_SHA:
        print("BLOCKED: PARAMS_SHA != LOCKED")
        raise SystemExit(4)
    return lock


def params8() -> str:
    import tcorrupt as tc

    return str(tc.PARAMS_SHA)[:8]


def time_guard() -> bool:
    """True when less than 600 s remain or a STOP marker exists."""
    import time

    end = int(os.environ.get("JOB_END_EPOCH", "0") or 0)
    if end and end - time.time() < 600:
        return True
    jid = os.environ.get("SLURM_JOB_ID")
    chain = os.environ.get("CHAIN_DIR")
    if jid and chain and (Path(chain) / f"STOP_{jid}").exists():
        return True
    return False


def chain_dir() -> Path:
    v = os.environ.get("CHAIN_DIR")
    return Path(v) if v else EXP / "logs" / "chain"
