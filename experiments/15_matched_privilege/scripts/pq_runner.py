#!/usr/bin/env python3
"""pq_runner — the exp-15/16 queue runner (both nodes).

Reloads the YAML before every selection, honours PAUSE, polls when blocked,
retries a resumable item once then quarantines, guards quota, runs hooks, and
rewrites the STATUS.md queue table between QUEUE markers.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP12 = REPO / "experiments" / "12_degraded_ir_distill"


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_env(path: Path) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def quota_free_gb() -> float | None:
    try:
        out = subprocess.run(["quota", "-s"], capture_output=True, text=True).stdout
        m = re.search(r"(\d+)G\s+(\d+)G\s+(\d+)G", out)
        if m:
            return float(m.group(3)) - float(m.group(1))
    except Exception:
        pass
    try:
        out = subprocess.run(["df", "-B1G", str(Path.home())], capture_output=True,
                             text=True).stdout.splitlines()[-1].split()
        return float(out[3])
    except Exception:
        return None


class Runner:
    def __init__(self, args):
        self.args = args
        self.exp_dir = Path(args.exp_dir)
        self.chain = self.exp_dir / "logs" / "chain"
        self.chain.mkdir(parents=True, exist_ok=True)
        self.state = self.chain
        for sub in ("failed", "quarantine"):
            (self.state / sub).mkdir(exist_ok=True)
        self.env = {"PY": sys.executable, "REPO": str(REPO), "EXP": str(self.exp_dir),
                    "DV_ROOT": "", "HANDOFF": "", "EXP09": str(REPO / "experiments/09_graph_fusion"),
                    "EXP11": str(REPO / "experiments/11_thermal_corruption_bench"),
                    "EXP16": str(REPO / "experiments/16_privilege_ladder")}
        self.env.update(_read_env(EXP12 / "logs" / "node.env"))
        self.env["EXP"] = str(self.exp_dir)

    def expand(self, s: str) -> str:
        s = str(s).replace("{exp}", str(self.exp_dir)).replace("{repo}", str(REPO))
        for k in sorted(self.env, key=len, reverse=True):
            v = self.env.get(k, "")
            if v:
                s = s.replace("${" + k + "}", v).replace("$" + k, v)
        return s

    def load(self) -> list[dict]:
        items = []
        for q in self.args.queue:
            p = Path(self.expand(q))
            if not p.is_absolute():
                p = REPO / p
            if not p.exists():
                continue
            for it in yaml.safe_load(p.read_text()).get("items", []):
                it = dict(it)
                it["_src"] = str(p)
                items.append(it)
        return items

    def path(self, s: str) -> Path:
        p = Path(self.expand(s))
        return p if p.is_absolute() else REPO / p

    def status_of(self, it: dict) -> str:
        i = str(it["id"])
        if self.path(it["done"]).exists():
            return "done"
        if it.get("disabled"):
            return "disabled"
        if (self.state / "quarantine" / i).exists():
            return "quarantined"
        if (self.state / "failed" / f"{i}.rc").exists():
            return "failed"
        for r in it.get("requires") or []:
            if str(r).startswith("any:"):
                if not any(self.path(a).exists() for a in str(r)[4:].split("|")):
                    return "blocked"
                continue
            if not self.path(r).exists():
                return "blocked"
        return "ready"

    def pick(self, items: list[dict]) -> dict | None:
        ready = [it for it in items if self.status_of(it) == "ready"]
        # higher prio first; equal prio -> YAML order (stable, index tie-break)
        order = {id(it): i for i, it in enumerate(items)}
        ready.sort(key=lambda it: (-float(it.get("prio", 0)), order[id(it)]))
        return ready[0] if ready else None

    def write_status(self, items: list[dict], current: str = ""):
        start = "<!-- QUEUE:START -->"
        end = "<!-- QUEUE:END -->"
        lines = [start, f"updated {now()} · current `{current or '-'}`",
                 "| prio | id | kind | status | est_node_h | done |",
                 "|---:|---|---|---|---:|---|"]
        for it in sorted(items, key=lambda x: -float(x.get("prio", 0))):
            lines.append(f"| {it.get('prio')} | {it['id']} | {it.get('kind','')} | "
                         f"{self.status_of(it)} | {it.get('est_node_h','')} | `{it['done']}` |")
        lines.append(end)
        tbl = "\n".join(lines)
        p = Path(self.args.status)
        old = p.read_text() if p.exists() else ""
        if start in old and end in old:
            new = re.sub(re.escape(start) + r".*?" + re.escape(end), tbl, old, flags=re.S)
        else:
            new = old + "\n" + tbl + "\n"
        p.write_text(new)

    def event(self, msg: str):
        with open(self.chain / "events.log", "a") as f:
            f.write(f"{now()} {msg}\n")

    def hook(self):
        for h in self.args.hook or []:
            try:
                subprocess.run(self.expand(h), shell=True, cwd=str(REPO), timeout=60,
                               capture_output=True, text=True)
            except Exception as exc:
                self.event(f"hook failed: {h}: {exc}")

    def remaining_s(self) -> float:
        end = int(os.environ.get("JOB_END_EPOCH", "0") or 0)
        return float(end - time.time()) if end else float("inf")

    def fits(self, it: dict, rem: float) -> bool:
        if rem == float("inf"):
            return True
        need = float(it.get("est_node_h", 0) or 0) * 3600 * 1.15 + 600
        if it.get("kind") in ("cpu", "eval"):
            need = min(need, 1800)
        return rem >= need

    def run_item(self, it: dict) -> int:
        i = str(it["id"])
        cmd = self.expand(it["cmd"])
        (self.state / "current.json").write_text(json.dumps({"id": i, "start": now(),
                                                              "cmd": cmd}, indent=1))
        self.event(f"start {i}")
        logp = self.chain / "items"
        logp.mkdir(exist_ok=True)
        with open(logp / f"{i}.log", "a") as log:
            rc = subprocess.run(["bash", "-lc", cmd], cwd=str(REPO), env={**os.environ, **self.env},
                                stdout=log, stderr=subprocess.STDOUT).returncode
        self.event(f"exit {i} rc={rc} done={self.path(it['done']).exists()}")
        (self.state / "current.json").write_text("{}")
        return rc

    def handle(self, it: dict, rc: int) -> str:
        i = str(it["id"])
        done = self.path(it["done"]).exists()
        if rc == 0 and done:
            (self.state / "failed" / f"{i}.rc").unlink(missing_ok=True)
            return "ok"
        if rc == 3:
            return "timeguarded"
        f = self.state / "failed" / f"{i}.rc"
        prev = int(f.read_text()) if f.exists() else 0
        f.write_text(str(rc))
        # retry once only if resumable
        last = self.exp_dir / "runs" / i / "weights" / "last.pt"
        if prev == 0 and last.exists():
            self.event(f"retry {i} (resumable)")
            return "retry"
        (self.state / "quarantine" / i).write_text(f"rc {rc} after retry\n")
        self.event(f"quarantine {i}")
        return "quarantined"

    def dry_run(self):
        items = self.load()
        it = self.pick(items)
        print(json.dumps({"first": it["id"] if it else None,
                          "ready": sum(1 for x in items if self.status_of(x) == "ready"),
                          "total": len(items)}, indent=1))
        return 0

    def run(self) -> int:
        consecutive = 0
        while True:
            if (self.chain / "PAUSE").exists():
                self.event("PAUSE; exiting")
                return 0
            items = self.load()
            self.hook()
            self.write_status(items)
            it = self.pick(items)
            if it is None:
                if all(self.status_of(x) in ("done", "disabled", "quarantined")
                       for x in items):
                    self.event("nothing left")
                    return 0
                rem = self.remaining_s()
                if rem <= 0:
                    self.event("time guard")
                    return 3
                sleep = min(self.args.poll_s, max(1.0, rem))
                self.event(f"blocked; poll {sleep:.0f}s")
                time.sleep(sleep)
                continue
            if not self.fits(it, self.remaining_s()):
                self.event("no item fits the remaining window; exit 3")
                return 3
            free = quota_free_gb()
            if free is not None and free < self.args.quota_min_gb:
                (self.chain / "QUOTA_LOW").write_text(f"{free:.1f} GB free\n")
                self.event(f"QUOTA_LOW {free:.1f} GB; poll")
                time.sleep(self.args.poll_s)
                continue
            (self.chain / "QUOTA_LOW").unlink(missing_ok=True)
            rc = self.run_item(it)
            if rc == 0 and not self.path(it["done"]).exists():
                rc = 1
            outcome = self.handle(it, rc)
            if outcome == "timeguarded":
                return 3
            if outcome == "ok":
                consecutive = 0
            elif outcome == "retry":
                continue
            else:
                consecutive += 1
                if consecutive >= 3:
                    (self.chain / "CRASHED").write_text(f"{now()}\n")
                    self.event("CRASHED (3 consecutive item failures); poll")
                    consecutive = 0
                    time.sleep(self.args.poll_s)
            if self.args.once:
                return 0 if outcome == "ok" else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", action="append", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--exp-dir", default=str(EXP))
    ap.add_argument("--hook", action="append", default=[])
    ap.add_argument("--poll-s", type=float, default=900.0)
    ap.add_argument("--quota-min-gb", type=float, default=10.0)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--once", action="store_true")
    args = ap.parse_args()
    r = Runner(args)
    if args.dry_run:
        return r.dry_run()
    return r.run()


if __name__ == "__main__":
    raise SystemExit(main())
