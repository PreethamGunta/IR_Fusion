#!/usr/bin/env python3
"""Sequential priority queue for node 1.

Picks the highest-priority item whose ``done`` file is absent and whose
``requires`` files exist.  Blocked items are skipped (never waited on), so the
GPU keeps working on anything runnable.  Exit codes: 0 queue finished, 3 time
guard / window too short, 4 BLOCKED (needs a human), other = child failure.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]


def _expand(s: str) -> str:
    return (str(s).replace("{exp}", str(EXP)).replace("{repo}", str(REPO))
            .replace("$EXP", str(EXP)).replace("$REPO", str(REPO))
            .replace("$PY", sys.executable))


def _done(path: str) -> bool:
    p = Path(_expand(path))
    return p.exists()


def _requires_ok(reqs) -> bool:
    return all(Path(_expand(r)).exists() for r in (reqs or []))


def _remaining() -> float:
    end = int(os.environ.get("JOB_END_EPOCH", "0") or 0)
    return float(end - time.time()) if end else float("inf")


def _status_table(items, status_path: Path) -> None:
    rows = ["| id | prio | status | est A100-h | est node-h | actual h | run dir |",
            "|---|---:|---|---:|---:|---:|---|"]
    for it in items:
        done = "done" if _done(it.get("done", "")) else (
            "ready" if _requires_ok(it.get("requires")) else "blocked")
        rows.append(f"| {it.get('id','')} | {it.get('prio','')} | {done} | "
                    f"{it.get('est_a100_h','')} | {it.get('est_node_h','')} | "
                    f"{it.get('actual_h','')} | {it.get('run_dir','')} |")
    table = "\n".join(rows)
    if status_path.exists():
        txt = status_path.read_text()
        if "<!-- QUEUE:START -->" in txt and "<!-- QUEUE:END -->" in txt:
            txt = re.sub(r"<!-- QUEUE:START -->.*?<!-- QUEUE:END -->",
                         "<!-- QUEUE:START -->\n" + table + "\n<!-- QUEUE:END -->",
                         txt, flags=re.S)
            status_path.write_text(txt)
            return
    status_path.write_text(txt + "\n<!-- QUEUE:START -->\n" + table
                           + "\n<!-- QUEUE:END -->\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the selected item and command, then exit")
    args = ap.parse_args()

    qpath = Path(args.queue)
    items = yaml.safe_load(qpath.read_text())["items"]
    items.sort(key=lambda x: (int(x.get("prio", 99)), str(x.get("id", ""))))

    while True:
        runnable, blocked = [], []
        for it in items:
            if _done(it.get("done", "")):
                continue
            (runnable if _requires_ok(it.get("requires")) else blocked).append(it)
        if not runnable:
            print(f"[queue] nothing runnable; {len(blocked)} blocked")
            _status_table(items, Path(args.status))
            return 0

        item = runnable[0]
        rem = _remaining()
        est_ep = float(item.get("est_epoch_min", 0) or 0)
        if item.get("kind") == "train" and est_ep > 0:
            if rem < 1.5 * est_ep * 60 + 600:
                evals = [x for x in runnable if x.get("kind") in ("eval", "cpu")]
                if evals:
                    item = evals[0]
                else:
                    print(f"[queue] window {rem/60:.0f} min too short for "
                          f"{item['id']} ({est_ep:.1f} min/epoch); returning 3")
                    _status_table(items, Path(args.status))
                    return 3

        cmd = [_expand(c) for c in item["cmd"]]
        env = dict(os.environ)
        env["CHAIN_DIR"] = str(EXP / "logs" / "chain")
        jid = env.get("TC_SRUN_JOBID")
        if jid and shutil.which("srun"):
            cmd = ["srun", "--jobid", str(jid), "--ntasks=1",
                   "--cpus-per-task=16", "--kill-on-bad-exit=1", "--"] + cmd
        print(f"[queue] start {item['id']} at {time.strftime('%Y-%m-%dT%H:%M:%S')}")
        print(f"[queue] cmd {' '.join(cmd)}", flush=True)
        if args.dry_run:
            print(f"[queue] DRY-RUN selected {item['id']}; not executing")
            return 0
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(REPO), env=env).returncode
        dt = time.time() - t0
        item["actual_h"] = round(dt / 3600, 2)
        chain = Path(env["CHAIN_DIR"])
        chain.mkdir(parents=True, exist_ok=True)
        if rc == 0 and _done(item.get("done", "")):
            (chain / "crashes").write_text("0\n")
        _status_table(items, Path(args.status))
        print(f"[queue] {item['id']} exit {rc} after {dt/60:.1f} min")
        if args.once:
            return rc
        if rc == 3:
            return 3
        if rc == 4:
            return 4
        if rc != 0:
            return rc


if __name__ == "__main__":
    raise SystemExit(main())
