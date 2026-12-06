#!/usr/bin/env python3
"""One-line status for a node (safe on the login node)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]


def _node_paths(node):
    if node == "n1":
        return (REPO / "experiments" / "13_evidence_budget" / "logs",
                REPO / "experiments" / "11_thermal_corruption_bench" / "logs" / "chain",
                "nqa")
    return (REPO / "experiments" / "14_evidence_gated_labels" / "logs",
            REPO / "experiments" / "12_degraded_ir_distill" / "logs" / "chain",
            "nqb")


def _job(jobname):
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""),
                              "-h", "-n", jobname, "-o", "%i %T"],
                             capture_output=True, text=True).stdout.strip()
    except Exception:
        return None, "?"
    if not out:
        return None, "idle"
    parts = out.split()
    return parts[0], (parts[1] if len(parts) > 1 else "?")


def _gates():
    out = []
    for k in range(11, 17):
        root = REPO / "experiments"
        matches = list(root.glob(f"{k:02d}_*/results/**/verdict.json"))
        matches += list(root.glob(f"{k:02d}_*/results/gates/*.json"))
        for p in sorted(matches):
            try:
                d = json.loads(p.read_text())
                dec = d.get("decision") or d.get("status") or "?"
            except Exception:
                dec = "?"
            out.append(f"{p.parent.parent.parent.name}:{p.parent.name}={dec}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", choices=["n1", "n2"], required=True)
    args = ap.parse_args()
    logs, chain, jobname = _node_paths(args.node)
    sj = logs / "status.json"
    d = {}
    if sj.exists():
        try:
            d = json.loads(sj.read_text())
        except Exception:
            d = {}
    c = d.get("counts", {})
    jid, state = _job(jobname)
    if jid is None:
        jid = d.get("job") or "-"
    link = d.get("link", "0")
    item = d.get("current") or "-"
    done = f"{c.get('done', 0)}/{sum(c.values()) if c else 0}"
    free_gb = shutil.disk_usage(str(REPO)).free / (1024 ** 3)
    human = []
    if c.get("quarantined", 0):
        human.append(f"quarantined={c['quarantined']}")
    if int(d.get("crashes_mq", 0) or 0) >= 3:
        human.append("3 crashes")
    if free_gb < 50:
        human.append("disk<50GB")
    blocked = chain / "BLOCKED_MQ"
    if blocked.exists():
        human.append("BLOCKED_MQ")
    if not (REPO / "experiments" / "11_thermal_corruption_bench" /
            "params" / "LOCKED_v1.json").exists() and \
            time.strftime("%Y-%m-%d") > "2026-12-20":
        human.append("no LOCK")
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"{args.node.upper()} {utc} job={jid}({state}) link={link} item={item} "
          f"done={done} ready={c.get('ready', 0)} blocked={c.get('blocked', 0)} "
          f"retry={c.get('retry-wait', 0)} quarantined={c.get('quarantined', 0)} "
          f"crashes={d.get('crashes_mq', 0)} disk_free={free_gb:.0f}GB "
          f"gates: {' '.join(_gates()) or '-'} HUMAN: {'; '.join(human) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
