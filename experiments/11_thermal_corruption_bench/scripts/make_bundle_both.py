#!/usr/bin/env python3
"""Build the combined node-1 + node-2 ThermalChain bundle.

Node 1 is rebuilt with make_bundle.py (full local artifacts). Node 2 uses the
tracked exp-12 tree and result JSONs because its home is not readable by this
account. A dense both-node report, failure ledger and exact-file manifests are
added at the top level.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import math
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

EXP11 = Path(__file__).resolve().parents[1]
REPO = EXP11.parents[1]
EXP12 = REPO / "experiments" / "12_degraded_ir_distill"
_exports = sorted(EXP12.glob("export_node2_*"))
N2_EXPORT = _exports[-1] if _exports else None
SCRIPTS = EXP11 / "scripts"
sys.path.insert(0, str(SCRIPTS))
import make_bundle as mb  # noqa: E402

STAMP = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def val(d, key):
    if d is None:
        return None
    if key == "clean_AP":
        return (d.get("clean") or {}).get("AP")
    return d.get(key)


def n1_eval_rows():
    rows = []
    for p in sorted((EXP11 / "results" / "eval").glob("*.json")):
        d = load(p)
        if not isinstance(d, dict) or "models" in d:
            continue
        rows.append({
            "file": str(p.relative_to(REPO)),
            "run": d.get("run"), "split": d.get("split"),
            "protocol": d.get("protocol"),
            "clean_AP": val(d, "clean_AP"),
            "mPC": d.get("mPC"), "mPC_L13": d.get("mPC_L13"),
            "mPC_L45": d.get("mPC_L45"), "rPC": d.get("rPC"),
            "mPC_heldout": d.get("mPC_heldout"),
            "mPC_heldout_primary_excl_S2": d.get("mPC_heldout_primary_excl_S2"),
            "n_images": d.get("n_images"),
            "maxdet300": d.get("maxdet300_reported"),
        })
    return rows


def n1_paired_rows():
    d = load(EXP11 / "results" / "eval" / "paired_summary.json")
    if not d:
        return []
    rows = []
    for name, r in d.get("models", {}).items():
        w = r.get("worst_family") or {}
        rows.append({"model": name, "clean_AP": r.get("clean_AP"),
                     "mPC": r.get("mPC"), "mPC_L13": r.get("mPC_L13"),
                     "mPC_L45": r.get("mPC_L45"), "rPC": r.get("rPC"),
                     "mPC_seen": r.get("mPC_seen"),
                     "mPC_heldout": r.get("mPC_heldout"),
                     "mPC_heldout_L45": r.get("mPC_heldout_L45"),
                     "worst_family": w.get("name"), "worst_AP": w.get("AP")})
    return rows


def n2_eval_rows():
    rows = []
    seen = set()
    roots = [r for r in (N2_EXPORT, EXP12) if r is not None]
    for root in roots:
        for p in sorted((root / "results" / "eval").glob("*_val_sev135.json")):
            d = load(p)
            if not d or d.get("run") in seen:
                continue
            seen.add(d.get("run"))
            clean = d.get("clean") or {}
            rows.append({
                "file": str(p.relative_to(REPO)), "run": d.get("run"),
                "split": d.get("split"), "protocol": d.get("protocol"),
                "clean_AP": clean.get("AP"), "mPC": d.get("mPC"),
                "mPC_L13": d.get("mPC_L13"), "mPC_L45": d.get("mPC_L45"),
                "rPC": d.get("rPC"),
                "mPC_heldout": d.get("mPC_heldout"),
                "mPC_heldout_primary_excl_S2": d.get("mPC_heldout_primary_excl_S2"),
                "n_images": d.get("n_images"),
                "n_predictions": clean.get("n_predictions"),
            })
    return rows


def n2_contrasts():
    def get(run):
        return load(EXP12 / "results" / "eval" / f"{run}_val_sev135.json")
    metrics = ["mPC_heldout_primary_excl_S2", "mPC_L45", "mPC", "clean_AP"]
    out = []
    for metric in metrics:
        deltas = []
        for seed in (0, 1):
            a = val(get(f"a_yolo12s_s{seed}_e60"), metric)
            b = val(get(f"b_yolo12s_s{seed}_e60"), metric)
            if a is not None and b is not None:
                deltas.append(100.0 * (b - a))
        if deltas:
            out.append({"contrast": "b-a", "metric": metric,
                        "per_seed_pp": "[" + ", ".join(f"{x:.3f}" for x in deltas) + "]",
                        "mean_pp": sum(deltas) / len(deltas), "n_seeds": len(deltas)})
    a = val(get("a_yolo12s_s0_e60"), "mPC_heldout_primary_excl_S2")
    born = val(get("born_again_yolo12s_s0_e60"), "mPC_heldout_primary_excl_S2")
    if a is not None and born is not None:
        out.append({"contrast": "born_again-a", "metric": "mPC_heldout_primary_excl_S2",
                    "per_seed_pp": f"[{100*(born-a):.3f}]",
                    "mean_pp": 100 * (born - a), "n_seeds": 1})
    a = val(get("a_yolo12s_s0_e60"), "clean_AP")
    born = val(get("born_again_yolo12s_s0_e60"), "clean_AP")
    if a is not None and born is not None:
        out.append({"contrast": "born_again-a", "metric": "clean_AP",
                    "per_seed_pp": f"[{100*(born-a):.3f}]",
                    "mean_pp": 100 * (born - a), "n_seeds": 1})
    return out


def n2_runs():
    rows = []
    seen = set()
    roots = [r for r in (N2_EXPORT, EXP12) if r is not None]
    for root in roots:
        for p in sorted((root / "runs").glob("*/ref_meta.json")):
            d = load(p)
            if not d or p.parent.name in seen:
                continue
            seen.add(p.parent.name)
            run = p.parent.name
            csvp = p.parent / "results.csv"
            last = None
            if csvp.exists():
                try:
                    rr = list(csv.DictReader(open(csvp)))
                    last = rr[-1].get("epoch") if rr else None
                except Exception:
                    pass
            rows.append({"run": run, "mode": d.get("mode"), "fuse": d.get("fuse"),
                         "seed": d.get("seed"), "epochs": d.get("epochs_requested"),
                         "wall_h": d.get("wall_h"), "last_epoch": last,
                         "done": (p.parent / "DONE").exists()})
    return rows


def n2_queue():
    status_path = (N2_EXPORT / "STATUS.md") if N2_EXPORT and (N2_EXPORT / "STATUS.md").exists() else (EXP12 / "STATUS.md")
    txt = status_path.read_text()
    rows = []
    for line in txt.splitlines():
        if not line.startswith("| ") or line.startswith("| id ") or line.startswith("|---"):
            continue
        parts = [x.strip() for x in line.strip("|").split("|")]
        if len(parts) >= 3 and parts[2] in ("done", "pending", "blocked", "ready"):
            rows.append({"id": parts[0], "kind": parts[1], "status": parts[2],
                         "est_a100_h": parts[3] if len(parts) > 3 else "",
                         "done": parts[5] if len(parts) > 5 else ""})
    return rows


def n2_chain_summary():
    root = N2_EXPORT or EXP12
    logs = sorted((root / "logs" / "slurm").glob("nqb_*.out.gz"))
    c = {"n_logs": len(logs), "exit3": 0, "time_guard": 0, "successors": 0,
         "max_links": 0, "last_log": None, "crashes": None, "queue_state": None}
    for p in logs:
        try:
            t = gzip.decompress(p.read_bytes()).decode(errors="ignore")
        except Exception:
            continue
        c["exit3"] += t.count("runner exit 3")
        c["time_guard"] += t.count("time guard:")
        c["successors"] += t.count("[chain] successor")
        c["max_links"] += t.count("MAX_LINKS")
        c["last_log"] = p.name
    cp = root / "logs" / "chain" / "crashes"
    if cp.exists():
        c["crashes"] = cp.read_text().strip()
    qp = root / "logs" / "chain" / "queue_state.json"
    if qp.exists():
        c["queue_state"] = load(qp)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "thermalchain_both_2026-12-07.zip"))
    args = ap.parse_args()
    out_zip = Path(args.out)
    tmp_root = Path(REPO.parent / "tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="tc_both_", dir=tmp_root))
    node1 = stage / "node1"
    node2 = stage / "node2"
    node2.mkdir(parents=True, exist_ok=True)
    tables = stage / "tables"
    tables.mkdir(exist_ok=True)

    # --- node 1: reuse the proven node-1 bundler -------------------------
    subprocess.run([sys.executable, str(SCRIPTS / "make_bundle.py"),
                    "--stage", str(node1), "--out", str(stage / "node1_bundle.zip")],
                   check=True, capture_output=True, text=True)

    # --- node 2: tracked repo tree (local home is permission-denied) -----
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files",
                              "experiments/12_degraded_ir_distill"],
                             capture_output=True, text=True).stdout.splitlines()
    copied = 0
    for rel in tracked:
        src = REPO / rel
        if not src.exists() or src.suffix in (".pt", ".ckpt", ".bin"):
            continue
        dst = node2 / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1

    # --- exp-13 / exp-14 artifacts (C2; untracked results included) ------
    exp13_src = REPO / "experiments" / "13_evidence_budget"
    exp14_src = REPO / "experiments" / "14_evidence_gated_labels"
    big = shutil.ignore_patterns("*.pkl", "*.pt", "*.bin", "__pycache__", "*.pyc")
    if exp13_src.exists():
        for sub in ("results", "prereg", "reports"):
            s = exp13_src / sub
            if s.exists():
                shutil.copytree(s, stage / "exp13" / sub, ignore=big,
                                dirs_exist_ok=True)
        for f in ("STATUS_N1.md", "tests13b.log", "status.json"):
            p = exp13_src / "logs" / f
            if p.exists():
                (stage / "exp13" / "logs").mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, stage / "exp13" / "logs" / f)
        # keep the X02 DONE marker + two sample d' tables, not the 117 MB bulk
        x02 = stage / "exp13" / "results" / "X02"
        if x02.exists():
            tbls = sorted(x02.glob("dprime_val_fam_*.csv.gz"))
            for p in tbls[2:]:
                p.unlink()
    if exp14_src.exists():
        for sub in ("src", "scripts", "tests", "prereg"):
            s = exp14_src / sub
            if s.exists():
                shutil.copytree(s, stage / "exp14" / sub, ignore=big,
                                dirs_exist_ok=True)
        for f in ("README.md", "NOTES.md", "UPSTREAM_PIN.json", "C2_DONE"):
            p = exp14_src / f
            if p.exists():
                shutil.copy2(p, stage / "exp14" / f)

    # --- tables ----------------------------------------------------------
    n1e = n1_eval_rows()
    n1p = n1_paired_rows()
    n2e = n2_eval_rows()
    n2c = n2_contrasts()
    n2r = n2_runs()
    n2q = n2_queue()
    n2chain = n2_chain_summary()
    write_csv(tables / "node1_evals.csv", n1e,
              ["file", "run", "split", "protocol", "clean_AP", "mPC", "mPC_L13",
               "mPC_L45", "rPC", "mPC_heldout", "mPC_heldout_primary_excl_S2",
               "n_images", "maxdet300"])
    write_csv(tables / "node1_paired.csv", n1p,
              ["model", "clean_AP", "mPC", "mPC_L13", "mPC_L45", "rPC",
               "mPC_seen", "mPC_heldout", "mPC_heldout_L45", "worst_family", "worst_AP"])
    write_csv(tables / "node2_evals.csv", n2e,
              ["file", "run", "split", "protocol", "clean_AP", "mPC", "mPC_L13",
               "mPC_L45", "rPC", "mPC_heldout", "mPC_heldout_primary_excl_S2",
               "n_images", "n_predictions"])
    write_csv(tables / "node2_contrasts.csv", n2c,
              ["contrast", "metric", "per_seed_pp", "mean_pp", "n_seeds"])
    write_csv(tables / "node2_runs.csv", n2r,
              ["run", "mode", "fuse", "seed", "epochs", "wall_h", "last_epoch", "done"])
    write_csv(tables / "node2_queue.csv", n2q,
              ["id", "kind", "status", "est_a100_h", "done"])
    counts = {}
    for r in n2q:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    (stage / "tables" / "node2_queue_counts.json").write_text(json.dumps(counts, indent=1))
    (stage / "tables" / "node2_chain_summary.json").write_text(json.dumps(n2chain, indent=1))

    # --- dense both-node report ------------------------------------------
    def sr(v):
        return mb.sr2(v)

    n1e_tbl = mb.md_table(
        ["run", "split", "protocol", "clean AP", "mPC", "L13", "L45", "rPC", "held-out"],
        [[r["run"], r["split"], r["protocol"], sr(r["clean_AP"]), sr(r["mPC"]),
          sr(r["mPC_L13"]), sr(r["mPC_L45"]), sr(r["rPC"]), sr(r["mPC_heldout"])]
         for r in n1e])
    n1p_tbl = mb.md_table(
        ["model", "clean", "mPC", "L13", "L45", "held-out", "held-L45", "worst"],
        [[r["model"], sr(r["clean_AP"]), sr(r["mPC"]), sr(r["mPC_L13"]),
          sr(r["mPC_L45"]), sr(r["mPC_heldout"]), sr(r["mPC_heldout_L45"]),
          f"{r['worst_family']} ({sr(r['worst_AP'])})"] for r in n1p])
    n2e_tbl = mb.md_table(
        ["run", "clean AP", "mPC", "L13", "L45", "rPC", "held-out primary"],
        [[r["run"], sr(r["clean_AP"]), sr(r["mPC"]), sr(r["mPC_L13"]),
          sr(r["mPC_L45"]), sr(r["rPC"]), sr(r["mPC_heldout_primary_excl_S2"])]
         for r in n2e])
    n2chain_tbl = mb.md_table(
        ["nqb logs", "exit 3", "time-guard lines", "successor lines", "MAX_LINKS", "crashes", "current queue item"],
        [[n2chain["n_logs"], n2chain["exit3"], n2chain["time_guard"],
          n2chain["successors"], n2chain["max_links"], n2chain["crashes"],
          (n2chain.get("queue_state") or {}).get("id", "")]])
    n2c_tbl = mb.md_table(
        ["contrast", "metric", "per-seed pp", "mean pp", "n"],
        [[r["contrast"], r["metric"], r["per_seed_pp"], f"{r['mean_pp']:+.3f}",
          r["n_seeds"]] for r in n2c])
    n2r_tbl = mb.md_table(
        ["run", "mode", "seed", "epochs", "wall_h", "DONE"],
        [[r["run"], r["mode"], r["seed"], r["epochs"], r["wall_h"], r["done"]]
         for r in n2r])
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    remote = subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"],
                            capture_output=True, text=True).stdout.strip()
    sq1 = subprocess.run(["squeue", "-u", "preetham_g", "-o",
                          "%.8i %.8j %.8T %.10M %.12l %R"],
                         capture_output=True, text=True).stdout.strip()
    sq2 = subprocess.run(["squeue", "-u", "yash_gupta", "-o",
                          "%.8i %.8j %.8T %.10M %.12l %R"],
                         capture_output=True, text=True).stdout.strip()
    # top-level git provenance
    gd = stage / "git"
    gd.mkdir(exist_ok=True)
    for name, args in (("head.txt", ["rev-parse", "HEAD"]),
                       ("log.txt", ["log", "--oneline", "-40"]),
                       ("status.txt", ["status", "--short"]),
                       ("remote.txt", ["remote", "-v"])):
        (gd / name).write_text(subprocess.run(["git", "-C", str(REPO)] + args,
                                              capture_output=True, text=True).stdout)

    (node2 / "NODE2_RESTART.md").write_text("""# Node-2 restart after the successor storm

The export proves the stop was 79 `nqb` links, each with
`time guard: -0.04 h left`, exit 3 and a successor, until MAX_LINKS.
The current chain code unsets the stale `JOB_END_EPOCH` on resubmit; use a
fresh allocation.

```bash
cd ~/btp_ir
git pull --no-rebase
unset JOB_END_EPOCH CHAIN_LINK MAX_LINKS

# verify the two handoff checkpoints are in refs/
ls -lh refs/e14_v2_100ep/weights/best.pt refs/dual_ir_e14/weights/best.pt

# in tmux:
salloc --partition=gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G \
       --time=24:00:00 --ntasks=1 --nodelist=ub --job-name=nqb
bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
```

Do not use `scancel`; let the 24 h allocation expire. The `nqb` watchdog can
top up only after this fresh allocation is alive.
""")

    n1_report = (node1 / "BUNDLE_REPORT.md").read_text()
    report = f"""# ThermalChain — combined node 1 + node 2 bundle

Snapshot **{STAMP}** · repo HEAD `{head[:12]}` · remote `{remote}`

This is the reviewer-facing bundle. It contains node-1 full local artifacts
(code, metrics, run metadata, gates, filtered logs) and node-2's **tracked**
code/results/STATUS/reports. Node-2's home is permission-denied from this
account, so its local chain logs and untracked predictions are not included;
the exact missing list is in §8.

## 0. One-paragraph state

Node 1 completed all 100-epoch training arms and the main corruption sweeps.
G0 PASSES (mPC 0.4809, L3 drop 8.27 pp, 13 families >5 pp at L5) and the
E00-fixed seed spread is 0.455 pp (scale ×1.14, MDE5 0.57 pp). The paired
fused-model sweep shows E10/E14/E30 above E00 under corrupted IR with clean
RGB (paired mPC 0.5315 / 0.5217 / 0.5094 vs 0.4824; dual-IR 0.4653), but these
are paired-harness, val-only, single-seed and **PROVISIONAL**. Node 2 completed
a/b/born-again 60-epoch screens; the provisional B1 contrast is **b−a
+1.06 pp** primary held-out (2 seeds, clean +0.69 pp), but its chain stopped on
the duplicate guard/successor storm and is **idle** now. Node 1's live job
10982 is an **exp-13 multi-queue**, not the exp-11 chain; exp-11's remaining
P2/P6/P9 items are still pending. The main blockers are node-2 restart/handoff
verification and node-1 quota (216/220 GB).

## 1. Live Slurm state

```
node 1 (preetham_g):
{sq1 or "no jobs"}

node 2 (yash_gupta):
{sq2 or "no jobs"}
```

- Node 1 `10982` is a 24 h allocation running `experiments/13_evidence_budget`
  `multi_queue.py` over exp-11/13/13b queues; its current item is
  `h1_heldout_primary`. It is not an exp-11-only chain.
- Node 2 has **no jobs**; its chain is idle after the successor storm.

## 2. Node 1 results

### P3 reproduction (PASS)

E00 clean val **0.587382** (target 0.58757 ±0.0005), test **0.578286**
(target 0.57828 ±0.0002), paired square **0.588333**. `params_sha
1886c588…`, split `d888392d…`.

### G0 benchmark sanity (PASS, provisional)

Clean E00 0.587382; mPC **0.480861**; L3 mean drop **8.27 pp** (rule 8–25);
**13 families >5 pp at L5** (rule ≥6); worst `P2_hotsource` 0.1558.

### E00-fixed seed spread (clean val, pycocotools)

s0 0.582928 · s1 0.591290 · s2 0.590227; mean **0.588148**, sd **0.455 pp**,
threshold scale **×1.138**, single-seed decisive **0.910 pp**, MDE5 **0.570 pp**.

### Rect-IR full/clean metrics

{n1e_tbl}

### Paired fused-model sweep (IR corrupted pre-letterbox, RGB clean)

{n1p_tbl}

Paired AP is a different axis from rect `eval_corrupt`; do not mix the two in
one table. All paired numbers are val-only and single-seed.

## 3. Node 2 results (tracked artifacts)

- Timing **r = 0.633** (91.1 s/epoch); queue **155 items / 527.8 A100-h**.
- Screens: `a` and `b` s0/s1 at 60 epochs, born-again s0, evals, out-of-fold
  probe, MC variance, Pilot E1.
- B1 primary held-out `b−a` **+1.056 pp** mean (per-seed +1.141 / +0.971),
  clean +0.685 pp, L45 +1.321 pp; born-again ≈ `a` (+0.052 pp).
- Probe R² P3 0.72, P4 0.69, P5 0.40; mosaic leak false. Pilot E1 watch-class
  denial 0.88% → drop label-noise topic.
- Status table: **{counts.get('done',0)} done / {counts.get('pending',0)} pending
  / {counts.get('blocked',0)} blocked**.

### Why node 2 is idle (export evidence)

{n2chain_tbl}

The `nqb` links each reported `time guard: -0.04 h left`, exited 3 and
resubmitted, until `MAX_LINKS`. This is the historical expired
`JOB_END_EPOCH` successor storm, not a GPU failure; the current code unsets
the window on resubmit. Node 2 needs a **fresh salloc** restart, not a
checkpoint fix.

### Node-2 eval artifacts

{n2e_tbl}

### Node-2 contrasts (percentage points)

{n2c_tbl}

### Node-2 completed runs (tracked metadata)

{n2r_tbl}

## 4. What worked

- Node 1: all training arms (E00-fixed s0–s2, dual-IR E14, YOLO12m,
  E14+RGB-dropout, YOLO26s s0–s2) reached 100 epochs and DONE.
- Node 1: clean reproduction, G0, seed spread, full rect sweeps, paired fused
  sweep, and the paired summary are artifacts on disk.
- Node 2: 39 unit tests + CPU smoke; `r=0.633`; a/b/born-again screens; probe,
  MC, Pilot E1; the provisional `b−a` signal is positive and above the node-1
  noise floor.
- Cross-node: the E14 and dual-IR checkpoints are now in node-1 handoff
  (`e14_v2_100ep`, `dual_ir_e14`), so node 2's c/cp/d/A2/Pilot A are unblocked
  once it copies them into `refs/`.

## 5. What failed / incidents

**Node 1**

1. **Quota hard-full 220/220 GB** at 2026-12-06 21:41; `P4_dualir_full` died on
   `write_text` (`errno 122`). Fixed by freeing caches, gzipping old logs,
   atomic writes and per-cell resume. Current 216/220 GB — still tight.
2. **`s2_leakage.py` wrong path** (`parents[2]` → `experiments/`), so
   `P2_s2_leakage` failed with `ModuleNotFoundError: tcorrupt`. Fixed to
   `parents[1]`.
3. **3-channel `eval_corrupt` on 6-channel GFYOLO models** (E10/E14/E30)
   produced `0 channels`; routed to `eval_paired_corrupt`.
4. **Transient loop-script syntax errors** in old `salloc_chain.sh`/
   `run_salloc_chain.sh` versions; current files pass `bash -n`.
5. **Exp-11 queue is not the only live queue**: job 10982 is exp-13's
   multi-queue; exp-11 P2/P6/P9 remain pending.

**Node 2**

1. **Successor storm / duplicate guard**: `p2_gt_ident` was stopped because
   the duplicate key ignored `close_mosaic`/lambda/protocol/teacher; fixed in
   `73272f0`, but the chain stopped before `gt_ident2`.
2. **NVML false negative**: `nvidia-smi` fails (NVML 580.196 vs kernel
   580.178); CUDA/torch works. The chain now tests a real matmul.
3. **`gt_ident` invalid** (mosaic closed at epoch 0); rerun `gt_ident2` with
   `--close-mosaic 0`.
4. **E14/dual-IR handoff was missing** in the earlier snapshot; node-1
   handoff now has both. Node 2 must copy them into `refs/`.
5. **Idle now**: no `squeue` jobs; no c/cp/d/A2/e/full 100-ep arms; no gates,
   LOCK or locked-test score.

## 6. Exact file index

```
node1/                         # full node-1 bundle (make_bundle.py)
  code, docs, params, prereg, tests, slurm, src
  results/                     # all metrics JSON/CSV, gates
  runs/                        # run metadata (no weights)
  logs/                        # filtered chain events
  tables/                      # runs, evals, G0, seed, checkpoints, preds
  BUNDLE_REPORT.md             # detailed node-1 report
node2/experiments/12_degraded_ir_distill/
  STATUS.md, reports/, results/, runs/, logs/, scripts/, slurm/, src/, tests/
  reports/CURRENT_BOTH_NODES_2026-12-06.md
  reports/SITUATION_2026-12-06.md
tables/
  node1_evals.csv, node1_paired.csv
  node2_evals.csv, node2_contrasts.csv, node2_runs.csv, node2_queue.csv
  node2_queue_counts.json
git/                           # HEAD, log, status, remote
FILES.sha256
```

Raw weights and per-image predictions are excluded; node-1 manifests are in
`node1/tables/checkpoints.csv` and `node1/tables/preds.csv`.

## 7. What to do next

**Node 1**

- Keep the exp-11 queue moving: `P2_s2_leakage` is fixed; `P4_paired_summary`
  is done; `P6_regret_rgbdrop`, `P9_similarity`, `P9_spectral` remain.
- Quota is the limiter (216/220 GB). Approve deleting completed exp-11 raw
  preds (`results/preds`, 5.9 GB) after the bundle, or move them off quota.
- Current exp-13 job 10982 should be left alone; it is a valid 24 h allocation.

**Node 2**

```bash
cd ~/btp_ir
git pull --no-rebase
# verify/copy handoff into refs/ (node-1 now has both):
#   e14_v2_100ep/weights/best.pt
#   dual_ir_e14/weights/best.pt
# start one 24h salloc in tmux, then:
bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
```

The node-2 watchdog described in the chat can top up `nqb`; it must not touch
10965 (gone) or call `scancel`. Restart `gt_ident2` with `--close-mosaic 0`.

## 8. Node-2 export received

The node-2 export (`export_node2_20261207T1606Z`, 2.5 MB, 246 files) has been
pulled and is included under `node2/`. It contains the nqb logs, queue state,
STATUS, metrics, run/ref metadata and manifests. It does **not** contain a full
`salloc_chain.log` because node 2's chain writes Slurm `nqb_*.out` logs instead;
all of those are included (gzipped). Raw predictions and weights are excluded
by design.

Still optional if you want a second pass: a current `salloc_chain.log` if one
exists outside the nqb outputs, and any post-export results JSONs.

## 9. Caveats

- Node-1 paired/fused numbers are val-only, single-seed, **PROVISIONAL**.
- Node-2 `b−a` is 2 seeds, 60 epochs, **PROVISIONAL**.
- `maxDet=100` primary; maxDet 300 reported because val/test have >100 GT
  boxes on some images.
- The 09 GT has annotation id 0; pycocotools treats a match to id 0 as
  unmatched (one fixed false negative per arm, ~1e-5 AP).
- `nvidia-smi` is unreliable on this host; CUDA/torch is the readiness check.

---

## Appendix: node-1 detailed report (from `node1/BUNDLE_REPORT.md`)

{n1_report}
"""
    (stage / "BUNDLE_REPORT_BOTH.md").write_text(report)
    _ff = REPO / "docs" / "FAILURES_AND_FIXES_2026-12-07.md"
    if _ff.exists():
        (stage / "FAILURES_AND_FIXES.md").write_text(_ff.read_text())
    (stage / "README_FIRST.md").write_text(
        "# Read me first\n\n"
        f"Combined ThermalChain bundle, snapshot {STAMP}.\n\n"
        "Start with `BUNDLE_REPORT_BOTH.md` (dense both-node summary).\n"
        "Current failures + fixes (2026-12-07): `FAILURES_AND_FIXES.md`.\n"
        "Node-1 detail: `node1/BUNDLE_REPORT.md`.\n"
        "Node-2 tracked artifacts: `node2/experiments/12_degraded_ir_distill/`.\n"
        "Machine-readable tables: `tables/`.\n"
        "Missing node-2 local logs are listed in §8 of the report.\n")

    # --- checksums + zip -------------------------------------------------
    files = sorted(p for p in stage.rglob("*") if p.is_file()
                   and not p.name.endswith(".zip"))
    with open(stage / "FILES.sha256", "w") as f:
        for p in files:
            f.write(f"{mb.sha256(p)}  {p.relative_to(stage)}\n")
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, f"thermalchain_both/{p.relative_to(stage)}")
    print(f"node2 tracked files: {copied}")
    print(f"files: {len(files)}")
    print(f"zip:   {out_zip}")
    print(f"size:  {out_zip.stat().st_size/1e6:.2f} MB")
    print(f"sha256 {mb.sha256(out_zip)}")
    print(f"stage: {stage}")


if __name__ == "__main__":
    main()
