"""Verdict + report writer shared by the outcome scripts."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from . import paths


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(paths.REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _ledger_sha() -> str | None:
    from . import ledger

    try:
        return ledger.ledger_sha()
    except Exception:
        return None


def write_verdict(xid: str, decision: str, observed, thresholds, models,
                  n_seeds: int, out_dir, report_md_path: str | None = None,
                  table_md: str = "") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import tcorrupt as tc

    rec = {
        "id": xid,
        "decision": decision,
        "observed": observed,
        "thresholds": thresholds,
        "models": models,
        "n_seeds": int(n_seeds),
        "provisional": bool(n_seeds == 1),
        "git_sha": _git_sha(),
        "params_sha": tc.PARAMS_SHA,
        "ledger_sha": _ledger_sha(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "verdict.json").write_text(json.dumps(rec, indent=1, default=str))

    reports = paths.EXP / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    rp = Path(report_md_path) if report_md_path else reports / f"{xid}.md"
    lines = [
        f"# {xid}",
        "",
        f"**Decision:** {decision}",
        "",
        "## Pre-registered rule",
        "",
        _rule_text(xid),
        "",
        "## Observed",
        "",
        "```json",
        json.dumps(observed, indent=1, default=str),
        "```",
        "",
    ]
    if table_md:
        lines += ["## Table", "", table_md, ""]
    if n_seeds == 1:
        lines += ["**PROVISIONAL** (single seed)", ""]
    rp.write_text("\n".join(lines))
    rec["report"] = str(rp.relative_to(paths.REPO)) if rp.is_relative_to(paths.REPO) else str(rp)
    return rec


def _rule_text(xid: str) -> str:
    try:
        from . import ledger

        e = ledger.entry(xid.split("_")[0]) or {}
        return str(e.get("pass_if", "")) or "See prereg/FORECAST_LEDGER_v1.yaml."
    except Exception:
        return "See prereg/FORECAST_LEDGER_v1.yaml."
