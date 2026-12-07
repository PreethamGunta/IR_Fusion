#!/usr/bin/env python3
"""Multi-queue runner for nodes 1 and 2 (stdlib + PyYAML; never imports torch).

Exit codes: 0 all done, 3 time guard, 4 BLOCKED, 1 three consecutive crashes,
2 usage error, anything else is a bug.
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

EXP13 = Path(__file__).resolve().parents[1]
REPO = EXP13.parents[1]

EXTERNAL_MARKERS = ("$SHARE", "$HANDOFF", "/refs/", "LOCKED_v1.json",
                    "params_lock_approved", "tensorrt", "models/pretrained/",
                    "/data/", "d_star.json", "USE_", "/results/preds/",
                    "/H3/PASS", "/H3/EXTEND", "/X15/GO")


def read_node_env(path):
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Runner:
    def __init__(self, args):
        self.args = args
        self.fmt = args.format
        self.chain_dir = Path(args.chain_dir) if args.chain_dir else EXP13 / "logs" / "chain"
        self.state = self.chain_dir / "mq"
        for sub in ("failures", "blocked", "quarantine", "items"):
            (self.state / sub).mkdir(parents=True, exist_ok=True)
        self.status_path = Path(args.status)
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.items = self._load_queues()
        self.overrides = self._load_overrides()
        self.env = dict(os.environ)
        if args.node_env:
            self.env.update(read_node_env(args.node_env))
        self.env.setdefault("REPO", str(REPO))
        self.env.setdefault("PY", sys.executable)
        self.env.setdefault("TRT_PY", self.env["PY"])
        self.env["CHAIN_DIR"] = str(self.chain_dir)
        os.environ.update({k: str(v) for k, v in self.env.items()
                           if k in ("REPO", "PY", "DV_ROOT", "HANDOFF", "SHARE",
                                    "TRT_PY", "PIN_NODE", "CHAIN_DIR")})
        self._apply_overrides()
        self.items.sort(key=self._sort_key)
        self.actual_h = self._history_hours()

    # -- loading ---------------------------------------------------------
    def _load_queues(self):
        items = []
        seen = {}
        for q in self.args.queue:
            qp = Path(q)
            if not qp.is_absolute():
                qp = REPO / qp
            data = yaml.safe_load(qp.read_text()) or {}
            for it in data.get("items", []):
                for key in ("id", "prio", "kind", "done", "cmd"):
                    if key not in it:
                        print(f"usage error: item missing {key}: {it}", file=sys.stderr)
                        raise SystemExit(2)
                if it["id"] in seen:
                    print(f"usage error: duplicate id {it['id']} in "
                          f"{seen[it['id']]} and {qp}", file=sys.stderr)
                    raise SystemExit(2)
                seen[it["id"]] = str(qp)
                it = dict(it)
                it["_src"] = str(qp)
                it["_exp"] = str(qp.resolve().parents[1])
                it.setdefault("requires", [])
                items.append(it)
        return items

    def _load_overrides(self):
        o = {"prio": {}, "disable": set(), "enable": set(),
             "optional": set(), "extra_args": {}}
        for path in self.args.overrides or []:
            p = Path(path)
            if not p.is_absolute():
                p = REPO / p
            if not p.exists():
                continue
            d = yaml.safe_load(p.read_text()) or {}
            o["prio"].update({str(k): float(v) for k, v in (d.get("prio") or {}).items()})
            for k in d.get("disable") or []:
                o["disable"].add(str(k))
            for k in d.get("enable") or []:
                o["enable"].add(str(k))
                o["disable"].discard(str(k))
            for k in d.get("optional") or []:
                o["optional"].add(str(k))
            o["extra_args"].update({str(k): str(v)
                                    for k, v in (d.get("extra_args") or {}).items()})
        return o

    def _apply_overrides(self):
        for it in self.items:
            i = str(it["id"])
            if i in self.overrides["prio"]:
                it["prio"] = self.overrides["prio"][i]
            if i in self.overrides["disable"]:
                it["_disabled"] = True
            if i in self.overrides["enable"]:
                it["disabled"] = False
                it["_disabled"] = False
            if i in self.overrides["optional"]:
                it["_optional"] = True
            if i in self.overrides["extra_args"]:
                extra = self.overrides["extra_args"][i]
                if self.fmt == "n1":
                    it["cmd"] = list(it["cmd"]) + shlex.split(extra)
                else:
                    it["cmd"] = str(it["cmd"]) + " " + extra

    def _sort_key(self, it):
        p = float(it.get("prio", 99))
        return (p, str(it["id"])) if self.fmt == "n1" else (-p, str(it["id"]))

    def _history_hours(self):
        out = {}
        h = self.state / "history.jsonl"
        if h.exists():
            for line in h.read_text().splitlines():
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                out[d.get("id")] = out.get(d.get("id"), 0.0) + float(d.get("hours", 0) or 0)
        return out

    # -- expansion -------------------------------------------------------
    def expand(self, s, it) -> str:
        s = str(s)
        s = s.replace("{exp}", str(it["_exp"])).replace("{repo}", str(REPO))
        vals = {
            "TRT_PY": self.env.get("TRT_PY", self.env.get("PY", sys.executable)),
            "PY": self.env.get("PY", sys.executable),
            "SHARE": self.env.get("SHARE", ""),
            "HANDOFF": self.env.get("HANDOFF", ""),
            "DV_ROOT": self.env.get("DV_ROOT", ""),
            "EXP09": str(REPO / "experiments" / "09_graph_fusion"),
            "EXP11": str(REPO / "experiments" / "11_thermal_corruption_bench"),
            "EXP": (str(it["_exp"]) if self.fmt == "n1"
                    else self.env.get("EXP", str(it["_exp"]))),
            "REPO": str(REPO),
        }
        # leave the literal token when the value is unset (=> path does not exist)
        for name in sorted(vals, key=len, reverse=True):
            v = vals[name]
            if v == "":
                continue
            s = s.replace("${" + name + "}", str(v)).replace("$" + name, str(v))
        if self.fmt == "n2":
            s = os.path.expandvars(s)
        return s

    def rpath(self, s, it) -> Path:
        p = Path(os.path.expanduser(self.expand(s, it)))
        if not p.is_absolute():
            p = REPO / p
        return p

    def rcmd(self, it):
        if self.fmt == "n1":
            return [self.expand(c, it) for c in it["cmd"]]
        return self.expand(it["cmd"], it)

    # -- state -----------------------------------------------------------
    def _read_json(self, p):
        try:
            return json.loads(p.read_text())
        except Exception:
            return None

    def status_of(self, it) -> str:
        i = str(it["id"])
        if self.rpath(it["done"], it).exists():
            return "done"
        if it.get("_disabled") or it.get("disabled"):
            return "disabled"
        if (self.state / "quarantine" / i).exists():
            return "quarantined"
        bf = self.state / "blocked" / f"{i}.json"
        if bf.exists():
            try:
                age = time.time() - bf.stat().st_mtime
                if age < float(self.args.blocked_retry_h) * 3600:
                    return "retry-wait"
            except OSError:
                pass
        for r in it.get("requires") or []:
            if not self.rpath(r, it).exists():
                return "blocked"
        return "ready"

    def counts(self):
        c = {"done": 0, "disabled": 0, "quarantined": 0, "retry-wait": 0,
             "blocked": 0, "ready": 0}
        for it in self.items:
            c[self.status_of(it)] += 1
        return c

    def all_done(self):
        for it in self.items:
            if it.get("_optional") or self.status_of(it) == "disabled":
                continue
            if self.status_of(it) != "done":
                return False
        return True

    def _crashes(self) -> int:
        p = self.chain_dir / "crashes_mq"
        try:
            return int(p.read_text().strip())
        except Exception:
            return 0

    def write_status(self, current=""):
        counts = self.counts()
        rid = os.environ.get("SLURM_JOB_ID", "")
        link = os.environ.get("CHAIN_LINK", "0")
        lines = [
            f"# multi-queue status {self.fmt}",
            "",
            f"- utc: {now_utc()}",
            f"- job: {rid} link: {link}",
            f"- current: {current or '-'}",
            f"- crashes_mq: {self._crashes()}",
            "- counts: " + " ".join(f"{k}={v}" for k, v in counts.items()),
            "",
            "| id | src | prio | kind | status | est A100-h | est node-h | actual h |",
            "|---|---|---:|---|---|---:|---:|---:|",
        ]
        for it in self.items:
            est = float(it.get("est_a100_h", 0) or 0)
            act = self.actual_h.get(str(it["id"]), it.get("actual_h", 0) or 0)
            lines.append(f"| {it['id']} | {Path(it['_src']).name} | {it.get('prio')} | "
                         f"{it.get('kind')} | {self.status_of(it)} | {est:g} | "
                         f"{est * float(self.args.r):g} | {act:g} |")
        self.status_path.write_text("\n".join(lines) + "\n")
        sj = self.status_path.parent / "status.json"
        sj.write_text(json.dumps({"utc": now_utc(), "job": rid, "link": link,
                                  "current": current, "counts": counts,
                                  "crashes_mq": self._crashes(),
                                  "format": self.fmt}, indent=1))

    # -- execution -------------------------------------------------------
    def _tail(self, iid, n=20):
        p = self.state / "items" / f"{iid}.log"
        if not p.exists():
            return ""
        return "\n".join(p.read_text(errors="replace").splitlines()[-n:])

    def _write_blocked(self, iid, rc, reason=""):
        rec = {"utc": now_utc(), "rc": rc, "reason": reason,
               "tail": self._tail(iid)}
        (self.state / "blocked" / f"{iid}.json").write_text(json.dumps(rec, indent=1))

    def _failure(self, iid, rc):
        p = self.state / "failures" / f"{iid}.json"
        d = self._read_json(p) or {"count": 0}
        d["count"] = int(d.get("count", 0)) + 1
        d["last_rc"] = int(rc)
        d["utc"] = now_utc()
        d["tail"] = self._tail(iid)
        p.write_text(json.dumps(d, indent=1))
        if d["count"] >= int(self.args.max_fail):
            (self.state / "quarantine" / iid).write_text(
                f"failed {d['count']} times; last rc {rc}\n")

    def _fits(self, it, rem):
        if rem == float("inf"):
            return True
        kind = str(it.get("kind", ""))
        if kind == "train":
            ep = float(it.get("est_epoch_min", 0) or 0)
            if ep > 0:
                need = 1.5 * ep * 60 + 600
            else:
                need = 1.5 * float(it.get("est_a100_h", 0) or 0) * float(self.args.r) * 3600 + 600
        else:
            need = 900
        return rem >= need

    def _remaining(self):
        end = int(self.env.get("JOB_END_EPOCH", "0") or 0)
        return float(end - time.time()) if end else float("inf")

    def run(self) -> int:
        self.write_status()
        consecutive = 0
        while True:
            ready = [it for it in self.items if self.status_of(it) == "ready"]
            if not ready:
                self.write_status()
                if self.all_done():
                    return 0
                rem = self._remaining()
                if rem == float("inf"):
                    return 4  # no allocation time bound (tests/CI): legacy exit-4
                if rem <= 0:
                    return 3  # time guard reached: hand off to next allocation
                # rule 1: keep the allocation alive and poll for new inputs
                sleep_s = min(float(self.args.blocked_poll_s), rem)
                print(f"[mq] 0 ready; poll {sleep_s:.0f}s (rem {rem:.0f}s)",
                      flush=True)
                time.sleep(sleep_s)
                continue
            rem = self._remaining()
            chosen = None
            for it in ready:
                if self._fits(it, rem):
                    chosen = it
                    break
            if chosen is None:
                self.write_status()
                return 3
            iid = str(chosen["id"])
            cmd = self.rcmd(chosen)
            extra_env = dict(os.environ)
            extra_env["MQ_ITEM_ID"] = iid
            extra_env["CHAIN_DIR"] = str(self.chain_dir)
            start = time.time()
            self.write_status(current=iid)
            (self.state / "current.json").write_text(json.dumps(
                {"id": iid, "start": start, "cmd": cmd}, indent=1))
            print(f"[mq] start {iid} {now_utc()}", flush=True)
            log = open(self.state / "items" / f"{iid}.log", "a")
            try:
                if self.fmt == "n1":
                    rc = subprocess.run(cmd, cwd=str(REPO), env=extra_env,
                                        stdout=log, stderr=subprocess.STDOUT).returncode
                else:
                    rc = subprocess.call(str(cmd), shell=True, executable="/bin/bash",
                                         cwd=str(REPO), env=extra_env,
                                         stdout=log, stderr=subprocess.STDOUT)
            finally:
                log.close()
            dt = time.time() - start
            self.actual_h[iid] = self.actual_h.get(iid, 0.0) + dt / 3600.0
            with open(self.state / "history.jsonl", "a") as f:
                f.write(json.dumps({"id": iid, "rc": rc, "start": now_utc(),
                                    "end": now_utc(), "hours": round(dt / 3600, 4)}) + "\n")
            (self.state / "current.json").write_text("{}")
            done = self.rpath(chosen["done"], chosen).exists()
            print(f"[mq] exit {iid} rc={rc} after {dt/60:.1f} min done={done}",
                  flush=True)

            if rc == 0 and done:
                (self.state / "failures" / f"{iid}.json").write_text(
                    json.dumps({"count": 0, "last_rc": 0, "utc": now_utc(), "tail": ""}))
                (self.chain_dir / "crashes_mq").write_text("0")
                consecutive = 0
            elif rc == 3:
                if dt < float(self.args.fast3_s):
                    self._write_blocked(iid, rc, "fast exit 3")
                else:
                    self.write_status()
                    return 3
            elif rc == 4:
                self._write_blocked(iid, rc, "exit 4")
            else:
                self._failure(iid, rc)
                consecutive += 1
                if consecutive >= 3:
                    self.write_status()
                    return 1
            self.write_status()
            if self.args.once:
                return 0 if (rc == 0 and done) else (rc if rc in (3, 4) else 0)

    # -- modes -----------------------------------------------------------
    def dry_run(self) -> int:
        produced = set()
        for it in self.items:
            produced.add(str(self.rpath(it["done"], it)))
        broken = 0
        for it in self.items:
            st = self.status_of(it)
            print(f"{st} {it.get('prio')} {it['id']} {it['_src']}")
            if it.get("_disabled") or it.get("_optional") or it.get("disabled"):
                continue
            for r in it.get("requires") or []:
                rp = self.rpath(r, it)
                if rp.exists() or str(rp) in produced:
                    continue
                raw = str(r)
                external = any(m in raw for m in EXTERNAL_MARKERS)
                if not external:
                    print(f"BROKEN require {it['id']}: {rp}")
                    broken += 1
            raw = it["cmd"]
            flat = " ".join(str(c) for c in raw) if isinstance(raw, list) else str(raw)
            if re.search(r"/home[^ ]*/", flat):
                print(f"BROKEN literal path in {it['id']}")
                broken += 1
        return 4 if broken else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["n1", "n2"], required=True)
    ap.add_argument("--queue", action="append", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--overrides", action="append", default=[])
    ap.add_argument("--node-env", default=None)
    ap.add_argument("--chain-dir", default=None)
    ap.add_argument("--r", type=float, default=0.693)
    ap.add_argument("--blocked-retry-h", type=float, default=12.0)
    ap.add_argument("--max-fail", type=int, default=2)
    ap.add_argument("--fast3-s", type=float, default=90.0)
    ap.add_argument("--blocked-poll-s", type=float, default=900.0)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--runnable-count", action="store_true")
    g.add_argument("--once", action="store_true")
    args = ap.parse_args()

    runner = Runner(args)
    if args.runnable_count:
        n = sum(1 for it in runner.items if runner.status_of(it) == "ready")
        print(n)
        return 0
    if args.dry_run:
        return runner.dry_run()
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
