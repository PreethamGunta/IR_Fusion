#!/usr/bin/env python3
"""Build a dense, shareable ThermalChain node-1 bundle.

Includes: exp-11 code/docs, all run metadata (no weights/plots), all metrics
JSON/CSV, gate reports, filtered logs, git provenance, and generated CSVs +
a dense Markdown report. Raw preds and checkpoints are represented by
manifests (path/size/sha256) because they are hundreds of MB.

    python scripts/make_bundle.py --out /path/to/thermalchain_bundle.zip
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
STAMP = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(map(str, headers)) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def copy(src: Path, stage: Path, rel: str) -> bool:
    if not src.exists():
        return False
    dst = stage / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def run_meta_rows() -> list[dict]:
    rows = []
    for d in sorted((EXP / "runs").iterdir()):
        if not d.is_dir():
            continue
        candidates = [d]
        if d.name == "smoke":
            candidates = [x for x in sorted(d.iterdir()) if x.is_dir()]
        for run in candidates:
            rp = run / "ref_meta.json"
            if not rp.exists():
                continue
            meta = load_json(rp) or {}
            csvp = run / "results.csv"
            last_epoch = last_time = None
            if csvp.exists():
                try:
                    rr = list(csv.DictReader(open(csvp)))
                    if rr:
                        last_epoch = rr[-1].get("epoch")
                        last_time = rr[-1].get("time")
                except Exception:
                    pass
            rows.append({
                "run": run.name,
                "rel": str(run.relative_to(EXP)),
                "mode": meta.get("mode"),
                "fuse": meta.get("fuse") if meta.get("mode") == "pair" else "",
                "seed": meta.get("seed"),
                "epochs_requested": meta.get("epochs_requested"),
                "patience": meta.get("patience"),
                "close_mosaic": meta.get("close_mosaic"),
                "optimizer": meta.get("optimizer"),
                "wall_h": meta.get("wall_h"),
                "finished_utc": meta.get("finished_utc"),
                "resumed": meta.get("resumed"),
                "last_epoch": last_epoch,
                "last_time_s": last_time,
                "done": (run / "DONE").exists(),
            })
    return rows


def eval_rows() -> list[dict]:
    rows = []
    for p in sorted((EXP / "results" / "eval").glob("*.json")):
        d = load_json(p)
        if not isinstance(d, dict):
            continue
        base = {"file": str(p.relative_to(EXP))}
        if "models" in d:
            for m, rec in d["models"].items():
                cells = rec.get("cells", {})
                clean = cells.get("clean__clean", {}).get("AP")
                rows.append({**base, "kind": "paired", "model": m,
                             "run": m, "split": d.get("split"),
                             "protocol": "paired",
                             "clean_AP": clean,
                             "mPC": None, "mPC_L13": None, "mPC_L45": None,
                             "rPC": None, "n_images": d.get("n_images")})
            continue
        rows.append({
            **base, "kind": "ir_rect", "model": d.get("run"),
            "run": d.get("run"), "split": d.get("split"),
            "protocol": d.get("protocol"),
            "clean_AP": (d.get("clean") or {}).get("AP"),
            "mPC": d.get("mPC"), "mPC_L13": d.get("mPC_L13"),
            "mPC_L45": d.get("mPC_L45"), "rPC": d.get("rPC"),
            "n_images": d.get("n_images"),
            "maxdet300": d.get("maxdet300_reported"),
        })
    return rows


def g0_rows() -> list[dict]:
    p = EXP / "results" / "eval" / "e00_ir_val_full.json"
    d = load_json(p)
    if not d:
        return []
    clean = d["clean"]["AP"]
    pc = d["per_condition"]
    fams = list(pc)
    out = []
    for f in fams:
        aps = [pc[f][str(s)]["AP"] for s in range(1, 6) if str(s) in pc[f]]
        out.append({
            "family": f,
            "mean_AP": sum(aps) / len(aps),
            "L3_AP": pc[f]["3"]["AP"],
            "L3_drop_pp": 100 * (clean - pc[f]["3"]["AP"]),
            "L5_AP": pc[f]["5"]["AP"],
            "L5_drop_pp": 100 * (clean - pc[f]["5"]["AP"]),
        })
    return out


def sr2(v):
    if v is None:
        return ""
    if isinstance(v, float) and not math.isfinite(v):
        return ""
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def paired_partial() -> list[dict]:
    p = EXP / "logs" / "chain" / "salloc_chain.log"
    if not p.exists():
        return []
    text = p.read_text(errors="ignore")
    # only the current (last) salloc link
    idx = text.rfind("=== salloc link")
    if idx >= 0:
        text = text[idx:]
    rows = []
    rx = re.compile(r"\[paired\]\s+(\S+)\s+(\S+)\s+AP\s+([0-9.]+)")
    for line in text.splitlines():
        m = rx.search(line)
        if m:
            rows.append({"model": m.group(1), "condition": m.group(2),
                         "AP": float(m.group(3))})
    return rows


def git_text(args) -> str:
    return subprocess.run(["git", "-C", str(REPO)] + args, capture_output=True,
                          text=True).stdout


def filter_log(path: Path, patterns: str) -> str:
    if not path.exists():
        return ""
    rx = re.compile(patterns, re.I)
    out = []
    for line in path.read_text(errors="ignore").splitlines():
        if rx.search(line):
            out.append(line[:500])
    return "\n".join(out) + ("\n" if out else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / f"thermalchain_bundle_{DATE}.zip"))
    ap.add_argument("--stage", default=None)
    args = ap.parse_args()

    out_zip = Path(args.out)
    if args.stage:
        stage = Path(args.stage)
    else:
        tmp_root = Path(os.environ.get("TMPDIR", str(REPO.parent / "tmp")))
        tmp_root.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix="tc_bundle_", dir=str(tmp_root)))
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    # --- code, docs, params, prereg, tests, slurm -------------------------
    for rel in ("README.md", "STATUS.md", "DAY0.md", "HANDOVER_2026-12-04.md",
                ".gitignore", "params", "prereg", "src", "scripts", "tests",
                "slurm", "reports"):
        src = EXP / rel
        if src.is_file():
            copy(src, stage, rel)
        elif src.is_dir():
            for p in src.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".pyc"):
                    copy(p, stage, str(p.relative_to(EXP)))
    copy(EXP / "src" / "tcorrupt" / "API_FROZEN", stage, "src/tcorrupt/API_FROZEN")

    # --- run metadata (no weights/plots) ----------------------------------
    run_rows = run_meta_rows()
    for row in run_rows:
        run = EXP / row["rel"]
        for name in ("results.csv", "args.yaml", "ref_meta.json",
                     "code_state.json", "DONE"):
            copy(run / name, stage, f"{row['rel']}/{name}")

    # --- metrics / results (no preds) -------------------------------------
    for p in sorted((EXP / "results").rglob("*")):
        if not p.is_file() or "preds" in p.parts:
            continue
        if p.suffix.lower() in (".json", ".csv", ".md", ".txt"):
            copy(p, stage, str(p.relative_to(EXP)))

    # --- logs: filtered events + small full logs --------------------------
    ev = filter_log(EXP / "logs/chain/salloc_chain.log",
                    r"^=== salloc|^\[queue\]|^\[paired\]|^\[salloc\]|^\[loop\]|"
                    r"Traceback|RuntimeError|Error|BLOCKED|CRASHED|MAX_LINKS|"
                    r"SMOKE|PASSED|FAILED|gfdata|exit [0-9]")
    (stage / "logs").mkdir(parents=True, exist_ok=True)
    (stage / "logs/chain_events.txt").write_text(ev)
    ev2 = filter_log(EXP / "logs/slurm/nqa_10731.out",
                     r"^=== link|^\[queue\]|^\[chain\]|Traceback|RuntimeError|"
                     r"Killed|backgrounds|epochs completed|Starting training|gfdata")
    (stage / "logs/nqa_10731_events.txt").write_text(ev2)
    for rel in ("logs/day0_legacy_pytest.log",
                "logs/slurm/qsm_10729.out",
                "logs/chain/watchdog.log"):
        copy(EXP / rel, stage, rel)
    state = []
    for f in ("crashes", "salloc_rc", "ALL_DONE", "PAUSE", "BLOCKED", "CRASHED"):
        p = EXP / "logs" / "chain" / f
        state.append(f"{f}: {'present' if p.exists() else 'absent'}"
                     + (f" = {p.read_text().strip()}" if p.exists() and p.stat().st_size < 100 else ""))
    (stage / "logs/chain_state.txt").write_text("\n".join(state) + "\n")

    # --- dependency snapshot (read-only 09 interfaces) --------------------
    deps = [
        (EXP09 / "src/eval/coco_eval.py", "deps/09_graph_fusion/src/eval/coco_eval.py"),
        (EXP09 / "src/eval/geometry.py", "deps/09_graph_fusion/src/eval/geometry.py"),
        (EXP09 / "src/gfyolo/dv_coco.py", "deps/09_graph_fusion/src/gfyolo/dv_coco.py"),
        (EXP09 / "src/gfyolo/paired_dataset.py", "deps/09_graph_fusion/src/gfyolo/paired_dataset.py"),
        (EXP09 / "src/gfdata/unified_v2.py", "deps/09_graph_fusion/src/gfdata/unified_v2.py"),
        (EXP09 / "src/gfyolo/gf_trainer.py", "deps/09_graph_fusion/src/gfyolo/gf_trainer.py"),
        (EXP09 / "scripts/paired_bootstrap.py", "deps/09_graph_fusion/scripts/paired_bootstrap.py"),
        (EXP09 / "scripts/predict_export.py", "deps/09_graph_fusion/scripts/predict_export.py"),
    ]
    for src, rel in deps:
        copy(src, stage, rel)
    for r in ("e00_ir", "e14_v2_100ep", "e30_v2_100ep", "e10_v2_100ep"):
        for name in ("results.csv", "args.yaml", "ref_meta.json", "DONE"):
            copy(EXP09 / "runs" / r / name, stage,
                 f"deps/09_graph_fusion/runs_meta/{r}/{name}")
    (stage / "deps/README.md").write_text(
        "# Read-only dependencies\n\n"
        "These files are copied from the team's experiment 09/10 trees so the "
        "bundle is self-contained for reading. The ThermalChain code imports "
        "them read-only; they are not edited.\n\n"
        f"Repo HEAD: `{git_text(['rev-parse', 'HEAD']).strip()}`\n")

    # --- git provenance ---------------------------------------------------
    (stage / "git").mkdir(exist_ok=True)
    (stage / "git/log.txt").write_text(git_text(["log", "--oneline", "-40"]))
    (stage / "git/status.txt").write_text(git_text(["status", "--short"]))
    (stage / "git/remote.txt").write_text(git_text(["remote", "-v"]))
    (stage / "git/head.txt").write_text(git_text(["rev-parse", "HEAD"]))
    (stage / "git/exp11_log.txt").write_text(
        git_text(["log", "--oneline", "-40", "--", "experiments/11_thermal_corruption_bench"]))

    # --- tables -----------------------------------------------------------
    tables = stage / "tables"
    tables.mkdir(exist_ok=True)

    def write_csv(name, rows, headers):
        with open(tables / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    write_csv("runs.csv", run_rows,
              ["run", "rel", "mode", "fuse", "seed", "epochs_requested",
               "patience", "close_mosaic", "optimizer", "wall_h",
               "finished_utc", "resumed", "last_epoch", "last_time_s", "done"])
    evals = eval_rows()
    write_csv("evals.csv", evals,
              ["file", "kind", "model", "run", "split", "protocol",
               "clean_AP", "mPC", "mPC_L13", "mPC_L45", "rPC", "n_images",
               "maxdet300"])
    g0 = g0_rows()
    write_csv("g0_families.csv", g0,
              ["family", "mean_AP", "L3_AP", "L3_drop_pp", "L5_AP", "L5_drop_pp"])

    partial = paired_partial()
    write_csv("paired_partial.csv", partial, ["model", "condition", "AP"])

    # seed spread
    seed_path = EXP / "results" / "seed_spread.json"
    seed = load_json(seed_path) or {}
    if seed:
        write_csv("seed_spread.csv",
                  [{"seed": k, "clean_val_AP": v} for k, v in seed.get("seeds", {}).items()],
                  ["seed", "clean_val_AP"])

    # queue status
    q = yaml.safe_load((EXP / "slurm" / "queue_n1.yaml").read_text())["items"]

    def ex(s):
        return str(s).replace("{exp}", str(EXP)).replace("{repo}", str(REPO)).replace("$PY", "python")
    qrows = []
    for i in q:
        if Path(ex(i["done"])).exists():
            status = "done"
        elif all(Path(ex(r)).exists() for r in i.get("requires", [])):
            status = "ready"
        else:
            status = "blocked"
        qrows.append({"id": i["id"], "prio": i.get("prio"),
                      "kind": i.get("kind"), "status": status,
                      "done": i.get("done"),
                      "requires": ";".join(i.get("requires", []))})
    write_csv("queue.csv", qrows, ["id", "prio", "kind", "status", "done", "requires"])

    # checkpoints manifest
    ck = []
    for p in sorted((EXP / "runs").rglob("weights/*.pt")):
        if "smoke" in p.parts:
            continue
        ck.append({"path": str(p.relative_to(REPO)), "bytes": p.stat().st_size,
                   "sha256": sha256(p)})
    for name in ("e00_ir", "e14_v2_100ep", "e30_v2_100ep", "e10_v2_100ep"):
        p = EXP09 / "runs" / name / "weights" / "best.pt"
        if p.exists():
            ck.append({"path": str(p.relative_to(REPO)), "bytes": p.stat().st_size,
                       "sha256": sha256(p)})
    write_csv("checkpoints.csv", ck, ["path", "bytes", "sha256"])

    # preds manifest (excluded from the zip)
    pr = []
    for p in sorted((EXP / "results" / "preds").rglob("*.json")):
        pr.append({"path": str(p.relative_to(EXP)), "bytes": p.stat().st_size,
                   "sha256": sha256(p)})
    write_csv("preds.csv", pr, ["path", "bytes", "sha256"])

    # --- dense report -----------------------------------------------------
    cur = subprocess.run(["squeue", "-u", __import__("getpass").getuser(),
                          "-o", "%.8i %.8j %.8T %.10M %R"],
                         capture_output=True, text=True).stdout.strip()
    latest_events = "\n".join(ev.splitlines()[-12:])
    run_tbl = md_table(["run", "mode/fuse", "seed", "epochs", "wall_h", "DONE"],
                       [[r["run"], f"{r['mode'] or ''}/{r['fuse'] or ''}",
                         r["seed"], r["epochs_requested"], r["wall_h"], r["done"]]
                        for r in run_rows])
    eval_tbl = md_table(["model", "split", "protocol", "clean AP", "mPC", "L13", "L45", "rPC"],
                        [[r["model"], r["split"], r["protocol"],
                          sr2(r["clean_AP"]), sr2(r["mPC"]), sr2(r["mPC_L13"]),
                          sr2(r["mPC_L45"]), sr2(r["rPC"])]
                         for r in evals if r["kind"] == "ir_rect"])
    paired_tbl = md_table(["model", "split", "clean AP"],
                          [[r["model"], r["split"], sr2(r["clean_AP"])]
                           for r in evals if r["kind"] == "paired"])
    g0_tbl = md_table(["family", "mean AP", "L3 drop pp", "L5 drop pp"],
                      [[r["family"], f"{r['mean_AP']:.4f}", f"{r['L3_drop_pp']:.2f}",
                        f"{r['L5_drop_pp']:.2f}"] for r in g0])
    seed_tbl = md_table(["seed", "clean val AP"],
                        [[k, f"{v:.6f}"] for k, v in seed.get("seeds", {}).items()])
    ready = [r["id"] for r in qrows if r["status"] == "ready"]
    blocked = [r["id"] for r in qrows if r["status"] == "blocked"]
    done = [r["id"] for r in qrows if r["status"] == "done"]
    report = f"""# ThermalChain node-1 bundle

Snapshot **{STAMP}**

This bundle is the self-contained evidence record for node 1 of the
ThermalChain project: benchmark code, contracts, pre-registration, all
completed run metadata, every metrics/gate artifact, filtered logs, git
provenance, and manifests for the excluded weights/predictions.

## Executive summary

- **C1 benchmark** implemented: 15 operators, 7 stages, 5 severities,
  seen/held-out split, box-aware S2, in-memory transport codecs.
- **Harness reproduction PASS**: clean E00 val **0.587382**, test **0.578286**,
  paired square path **0.588333**.
- **G0 benchmark sanity PASS (provisional)**: clean E00 0.587382, mPC
  **0.480861**, L3 mean drop **8.27 pp**, 13 families >5 pp at L5, worst
  **P2_hotsource 0.1558**.
- **P1a seed spread (3 seeds)**: mean clean val **0.588148**, sd **0.455 pp**,
  threshold scale **×1.138**, single-seed decisive **0.910 pp**, MDE at 5 seeds
  **0.570 pp**.
- All 100-epoch training arms reached DONE: E00-fixed s0/s1/s2, dual-IR E14,
  YOLO12m, E14+RGB-dropout, YOLO26s s0/s1/s2.
- Evaluation is still running / partially complete; the current SLURM snapshot
  is below. No final locked-test table exists yet.

## Current SLURM state

```
{cur or 'no nqa job at snapshot time'}
```

Latest filtered events:

```
{latest_events}
```

## Completed runs

{run_tbl}

## Metrics artifacts (rect IR path)

{eval_tbl}

## Paired-path artifacts

{paired_tbl if paired_tbl else "None completed yet."}

Parent 09 control run metadata (E00/E14/E30/E10) is copied under
`deps/09_graph_fusion/runs_meta/`; checkpoints are in `tables/checkpoints.csv`.

## G0 family breakdown (E00, clean AP 0.587382)

{g0_tbl}

## Current paired run (partial, last salloc link)

{md_table(["model", "condition", "AP"], [[r["model"], r["condition"], f"{r['AP']:.4f}"] for r in partial[-20:]]) if partial else "No paired cells in the current log yet."}

## Seed spread (E00-fixed, clean val)

{seed_tbl}

## Queue

- **done**: {len(done)}
- **ready**: {', '.join(ready) if ready else 'none'}
- **blocked**: {', '.join(blocked) if blocked else 'none'}

`ready` at snapshot may include items whose dependencies are produced by the
currently running job; blocked items require node 2 or external assets.

## What is included / excluded

Included: exp-11 code, tests, SLURM scripts, params, prereg, reports, all
metrics JSON/CSV, run metadata, filtered logs, git state, dependency snapshot.

Excluded from the zip (manifests included):

- model checkpoints (`tables/checkpoints.csv`, sizes + sha256),
- raw per-condition predictions (`tables/preds.csv`, 554 MB at snapshot),
- dataset images, dataset caches, run plots.

Raw preds and weights remain in the working tree at the paths in the manifests.

## Key caveats

- The benchmark params are **not locked** yet; real-data calibration is pending.
- Single-seed and within-noise results are **provisional** everywhere.
- `maxDet=100` is the primary axis; maxDet 300 is reported because val/test have
  images with >100 GT boxes (val max 135, test max 194).
- The 09 GT numbers annotations from 0; pycocotools treats a match to id 0 as
  unmatched, so one annotation is a fixed false negative in every arm (~1e-5 AP).
- `nvidia-smi` on this node has an NVML/driver mismatch; `torch.cuda` works and
  is used for GPU checks.
- Fused E10/E14/E30 are 6-channel `GFYOLO` models and are evaluated through the
  paired harness, never the 3-channel `eval_corrupt` path.
- Locked-test and node-2/asset-dependent items are blocked (see queue table).

## How to reproduce

- Contract tests: `$PY -m pytest experiments/11_thermal_corruption_bench/tests -q`
- Clean E00 reproduction: see `DAY0.md` and `reports/P3_harness_repro.md`.
- Corruption sweep: `eval_corrupt.py` with `--protocol full`.
- Fused models: `eval_paired_corrupt.py --ir-protocol full`.
- Run metadata: `tables/runs.csv`; evals: `tables/evals.csv`.

## File map

```
README.md, STATUS.md, DAY0.md, HANDOVER_2026-12-04.md
src/tcorrupt/        benchmark API + API_FROZEN
src/tbench/          eval, metrics, bootstrap, locks, similarity
src/controls/        dual-IR / RGB-dropout + train_control
scripts/             queue, preflight, gates, characterisation, bundle
tests/               42 contract tests
params/ prereg/      parameter source + pre-registration
slurm/               salloc/srun loop, queue, watchdog, smoke
results/             metrics JSON/CSV, gates, epoch/seed metadata
runs/                run metadata only (weights excluded)
reports/             P3, G0, seed spread
logs/                filtered chain events + smoke/legacy logs
tables/              generated CSVs + manifests
deps/                read-only 09 interfaces copied for context
git/                 HEAD, log, status, remote
```
"""
    (stage / "BUNDLE_REPORT.md").write_text(report)
    (stage / "README_FIRST.md").write_text(
        "# Read me first\n\n"
        f"ThermalChain node-1 bundle, snapshot {STAMP}.\n\n"
        "Start with `BUNDLE_REPORT.md` (dense summary + tables).\n"
        "Machine-readable tables are in `tables/`.\n"
        "Code is under `src/`, `scripts/`, `tests/`.\n"
        "Raw preds/checkpoints are excluded; use `tables/preds.csv` and\n"
        "`tables/checkpoints.csv` for paths/sha256.\n")

    # --- checksums + zip --------------------------------------------------
    files = sorted(p for p in stage.rglob("*") if p.is_file())
    with open(stage / "FILES.sha256", "w") as f:
        for p in files:
            f.write(f"{sha256(p)}  {p.relative_to(stage)}\n")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, f"thermalchain_node1/{p.relative_to(stage)}")
    digest = sha256(out_zip)
    print(f"files: {len(files)}")
    print(f"zip:   {out_zip}")
    print(f"size:  {out_zip.stat().st_size/1e6:.2f} MB")
    print(f"sha256 {digest}")
    print(f"stage: {stage}")


if __name__ == "__main__":
    main()
