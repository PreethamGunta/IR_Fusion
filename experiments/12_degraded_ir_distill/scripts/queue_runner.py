#!/usr/bin/env python3
"""Run the node-2 queue in priority order.

Each item is ``{id, prio, est_a100_h, kind, requires: [paths], done: path, cmd}``.
The highest-priority item whose ``done`` file is absent and whose ``requires``
all exist is run in a child ``bash``.  Blocked items are skipped, so the GPU
never idles while anything is runnable.

Exit codes (consumed by ``slurm/chain.sbatch``)
-----------------------------------------------
0  every item is done
3  time guard: not enough window for the next item (chain resubmits)
4  nothing runnable but items remain (needs a human; see STATUS.md)
*  the child's own non-zero exit code (chain counts crashes)

After every item the queue table block in ``STATUS.md`` is rewritten from the
YAML (never hand-edited).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
START = "<!-- QUEUE:START -->"
END = "<!-- QUEUE:END -->"


def read_node_env() -> dict:
    """Read ``logs/node.env`` (chain.sbatch sources it but does not export it)."""
    p = EXP / "logs" / "node.env"
    out = {}
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def env_map() -> dict:
    node = read_node_env()
    dv = (os.environ.get("DV_ROOT") or node.get("DV_ROOT")
          or str(REPO / "experiments/09_graph_fusion/data/dronevehicle_v2/yolo"))
    handoff = (os.environ.get("HANDOFF") or node.get("HANDOFF")
               or str(Path(REPO).parent / "thermalchain_handoff"))
    return {
        "PY": sys.executable, "REPO": str(REPO), "EXP": str(EXP),
        "DV_ROOT": dv, "HANDOFF": handoff,
        "EXP09": str(REPO / "experiments/09_graph_fusion"),
        "EXP11": str(REPO / "experiments/11_thermal_corruption_bench"),
    }


def expand(value: str, env: dict) -> str:
    if not isinstance(value, str):
        return value
    out = value
    for key in ("PY", "REPO", "EXP", "DV_ROOT", "HANDOFF", "EXP09", "EXP11"):
        out = out.replace(f"${{{key}}}", env[key]).replace(f"${key}", env[key])
    return os.path.expandvars(out)


def resolve_path(value: str, env: dict) -> Path:
    q = Path(expand(value, env))
    return q if q.is_absolute() else (REPO / q).resolve()


def is_external(path: Path, env: dict) -> bool:
    """A checkpoint/handoff that a human or another node must provide."""
    handoff = Path(env["HANDOFF"]).resolve()
    refs = (EXP / "refs").resolve()
    p = path.resolve()
    return p == handoff or handoff in p.parents or p == refs or refs in p.parents


def load(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text()) or {}
    items = data.get("items") or []
    seen = set()
    for it in items:
        for key in ("id", "prio", "kind", "requires", "done", "cmd"):
            if key not in it:
                raise SystemExit(f"queue item missing {key!r}: {it}")
        if it["id"] in seen:
            raise SystemExit(f"duplicate queue id {it['id']!r}")
        seen.add(it["id"])
    return items


def status_of(it: dict, env: dict) -> str:
    if resolve_path(it["done"], env).exists():
        return "done"
    missing = [r for r in it["requires"]
               if not resolve_path(r, env).exists()]
    return "blocked" if missing else "pending"


def write_status(path: Path, items: list[dict], env: dict, extra: str = "") -> None:
    r = None
    try:
        tj = json.loads((EXP / "logs" / "timing.json").read_text())
        r = (tj.get("timing") or {}).get("r")
    except Exception:
        r = None
    lines = [START, "", "### Queue (generated from `slurm/queue_n2.yaml`)", "",
             "| id | kind | status | est A100-h | est node-h | done file |",
             "|---|---|---|---:|---:|---|"]
    tot = 0.0
    for it in items:
        st = status_of(it, env)
        h = float(it.get("est_a100_h") or 0.0)
        tot += h
        nh = f"{h * r:.1f}" if r else "?"
        lines.append(f"| {it['id']} | {it['kind']} | {st} | {h:g} | {nh} | "
                     f"`{it['done']}` |")
    lines += ["", f"Total planned: {tot:g} A100-h"
              + (f" -> {tot * r:.1f} node-h at r={r:.2f}" if r else ""), ""]
    if extra:
        lines += [extra, ""]
    lines += [END]
    block = "\n".join(lines)
    if path.exists():
        text = path.read_text()
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _old, tail = rest.split(END, 1)
            text = head + block + tail
        else:
            text = text.rstrip() + "\n\n" + block + "\n"
    else:
        text = block + "\n"
    path.write_text(text)


def select(items: list[dict], env: dict) -> list[dict]:
    out = []
    for it in items:
        if status_of(it, env) != "pending":
            continue
        out.append(it)
    return sorted(out, key=lambda it: (-float(it["prio"]), it["id"]))


def expected_seconds(it: dict, r: float | None) -> float:
    h = float(it.get("est_a100_h") or 0.0)
    if not h:
        return 0.0
    return h * (r or 1.3) * 3600.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--status", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    env = env_map()
    for k, v in env.items():
        os.environ[k] = v
    items = load(Path(args.queue))
    status = Path(args.status)
    write_status(status, items, env)

    if args.dry_run:
        dones = {resolve_path(it["done"], env) for it in items}
        broken = []
        optional_broken = []
        for it in items:
            for req in it["requires"]:
                p = resolve_path(req, env)
                if not p.exists() and p not in dones:
                    if is_external(p, env):
                        optional_broken.append((it["id"], f"external {p}"))
                    elif it.get("optional"):
                        optional_broken.append((it["id"], str(p)))
                    else:
                        broken.append((it["id"], str(p)))
            for m in re.finditer(r"/home[0-9]*/[A-Za-z0-9_.-]+/", it["cmd"]):
                broken.append((it["id"], f"hardcoded path {m.group(0)!r} in cmd"))
        for it in items:
            print(f"{status_of(it, env):8s} {it['prio']:>4} {it['id']}")
        if optional_broken:
            print("[queue] optional items still blocked (ignored):")
            for item_id, what in optional_broken:
                print(f"  - {item_id}: {what}")
        if broken:
            print("[queue] DRY-RUN BROKEN:")
            for item_id, what in broken:
                print(f"  - {item_id}: {what}")
            return 4
        print(f"[queue] dry-run ok: {len(items)} items, every require is "
              "present or produced by another item")
        return 0

    r = None
    try:
        r = json.loads((EXP / "logs" / "timing.json").read_text()).get("timing", {}).get("r")
    except Exception:
        pass

    while True:
        runnable = select(items, env)
        if not runnable:
            remaining = [it for it in items
                         if not resolve_path(it["done"], env).exists()]
            write_status(status, items, env)
            if remaining:
                if all(it.get("optional") for it in remaining):
                    print("[queue] only optional items remain; treating the "
                          "mandatory queue as finished:")
                    for it in remaining:
                        print(f"  - optional: {it['id']}")
                    return 0
                print("[queue] BLOCKED: no runnable item; missing requirements:")
                for it in remaining:
                    miss = [x for x in it["requires"]
                            if not resolve_path(x, env).exists()]
                    print(f"  - {it['id']}: needs {miss}")
                return 4
            print("[queue] all items done")
            return 0

        end = float(os.environ.get("JOB_END_EPOCH", "0") or 0)
        rem = (end - time.time()) if end else float("inf")
        chosen = None
        for it in runnable:
            if rem > 1.5 * expected_seconds(it, r) + 600.0:
                chosen = it
                break
        if chosen is None:
            short = [it for it in runnable
                     if it["kind"] in ("cpu", "setup")
                     or expected_seconds(it, r) <= max(rem - 600.0, 0)]
            if short:
                chosen = short[0]
            else:
                print(f"[queue] time guard: {rem / 3600:.2f} h left, no short item")
                return 3

        it = chosen
        print(f"[queue] {time.strftime('%Y-%m-%dT%H:%M:%S')} running {it['id']} "
              f"({it['kind']}, ~{it['est_a100_h']} A100-h): {it['cmd']}", flush=True)
        chain_dir = Path(os.environ.get("CHAIN_DIR", EXP / "logs" / "chain"))
        state = chain_dir / "queue_state.json"
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"id": it["id"], "started": time.time(),
                                     "cmd": it["cmd"]}, indent=1))
        rc = subprocess.call(it["cmd"], shell=True, executable="/bin/bash",
                             cwd=str(REPO), env=os.environ.copy())
        print(f"[queue] {it['id']} exit {rc}", flush=True)
        write_status(status, items, env)
        if rc == 0:
            crashes = chain_dir / "crashes"
            if crashes.exists():
                crashes.unlink()
            if not resolve_path(it["done"], env).exists():
                print(f"[queue] WARNING: {it['id']} exited 0 but done file "
                      f"{it['done']} is absent; marking as not done")
                return 1
            continue
        return rc


if __name__ == "__main__":
    raise SystemExit(main())
