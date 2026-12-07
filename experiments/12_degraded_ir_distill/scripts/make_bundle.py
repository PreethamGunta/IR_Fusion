#!/usr/bin/env python3
"""Build the merged ThermalChain bundle (node 1 + node 2) for review.

Adds ``thermalchain_node2/`` to the existing node-1 bundle, with a dense
situation report, machine-readable metrics, per-run/contrast tables, the code,
provenance and the small run artifacts.  Heavy artifacts (checkpoints,
per-image predictions) are deliberately excluded.

    python experiments/12_degraded_ir_distill/scripts/make_bundle.py \
      --existing-zip thermalchain_bundle_2026-12-06.zip \
      --out thermalchain_bundle_2026-12-06.zip
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "scripts"))
import queue_runner as qr  # noqa: E402

REAL_SKIP = ("smoke_", "timing_e00")


def read_json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return {}


def run(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return (p.stdout + "\n" + p.stderr).strip()
    except Exception as exc:
        return f"(failed: {exc})"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def collect() -> dict:
    timing = read_json(EXP / "logs" / "timing.json")
    timing = timing.get("timing", timing)
    runs = []
    for meta_p in sorted((EXP / "runs").glob("*/ref_meta.json")):
        name = meta_p.parent.name
        if any(name.startswith(s) for s in REAL_SKIP):
            continue
        meta = read_json(meta_p)
        ev = read_json(EXP / "results" / "eval" / f"{name}_val_sev135.json")
        if not ev:
            ev = read_json(EXP / "results" / "eval" / f"{name}_val_full.json")
        runs.append({
            "name": name,
            "arm": (meta.get("arm") or {}).get("id"),
            "seed": meta.get("seed"),
            "epochs": meta.get("epochs_requested"),
            "close_mosaic": meta.get("close_mosaic"),
            "wall_h": meta.get("wall_h"),
            "best_val_mAP50_95": meta.get("best_val_mAP50_95"),
            "kd_over_det_median": (meta.get("kd_over_det") or {}).get("median"),
            "teacher": meta.get("teacher_ckpt"),
            "clean_AP": (ev.get("clean") or {}).get("AP"),
            "mPC": ev.get("mPC"),
            "mPC_heldout": ev.get("mPC_heldout"),
            "mPC_heldout_L45": ev.get("mPC_heldout_L45"),
            "mPC_heldout_primary_excl_S2": ev.get("mPC_heldout_primary_excl_S2"),
            "mPC_heldout_L45_primary_excl_S2": ev.get("mPC_heldout_L45_primary_excl_S2"),
            "mPC_L45": ev.get("mPC_L45"),
            "eval_file": str((EXP / "results" / "eval" / f"{name}_val_sev135.json")
                             .relative_to(EXP)) if ev else None,
        })
    evals = {}
    for p in sorted((EXP / "results" / "eval").glob("*.json")):
        evals[p.stem] = read_json(p)
    probe = read_json(EXP / "results" / "probe" / "clean_ir.json")
    mc = read_json(EXP / "results" / "mc_variance.json")
    e1 = read_json(EXP / "results" / "pilot_E1_label_streams.json")
    tests = (EXP / "logs" / "tests.txt").read_text() if (EXP / "logs" / "tests.txt").exists() else ""
    views = read_json(EXP / "logs" / "smoke" / "summary.json")
    return {"timing": timing, "runs": runs, "evals": evals, "probe": probe,
            "mc": mc, "e1": e1, "tests": tests, "views": views}


def contrast(runs: list[dict], a: str, b: str) -> dict:
    def get(arm, seed, key):
        for r in runs:
            if r["arm"] == arm and r["seed"] == seed and r.get(key) is not None:
                return float(r[key])
        return None
    seeds = sorted({r["seed"] for r in runs if r["arm"] in (a, b)})
    out = {"a": a, "b": b, "seeds": [], "keys": {}}
    for key in ("mPC_heldout", "mPC_heldout_primary_excl_S2", "mPC",
                "mPC_L45", "clean_AP"):
        diffs = []
        for s in seeds:
            va, vb = get(a, s, key), get(b, s, key)
            if va is not None and vb is not None:
                diffs.append(round((vb - va) * 100, 3))  # percentage points
        if diffs:
            out["keys"][key] = {"pp_per_seed": diffs,
                                "mean_pp": round(sum(diffs) / len(diffs), 3),
                                "n": len(diffs)}
    out["seeds"] = seeds
    return out


def build_report(d: dict, queue: dict) -> str:
    t = d["timing"]
    r = t.get("r")
    runs = d["runs"]
    c = contrast(runs, "a", "b")
    cba = contrast(runs, "a", "born_again")
    probe = d["probe"]
    r2 = probe.get("r2", {})
    mc = d["mc"]
    mc_vals = [v["mean"] for f in (mc.get("grid") or {}).values()
               for v in f.values()]
    e1 = d["e1"]
    lines = []
    A = lines.append
    A("# GATE-IR / ThermalChain — node-2 situation report")
    A(f"\nSnapshot: **{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}** · "
      f"repo `{REPO.name}` · HEAD `{run(['git','-C',str(REPO),'rev-parse','--short','HEAD'])}`")
    A("\n## 0. One-paragraph summary\n")
    A("The 3-view degraded-IR distillation pipeline is implemented and verified. "
      "Before the host GPU broke, the run node completed 60-epoch screens for "
      "arms `a` (augmentation only) and `b` (clean-IR teacher), plus the "
      "born-again control, their evals, the out-of-fold probe and MC-variance "
      "grid. The paired `b − a` signal is **positive**: held-out mPC "
      f"**{c['keys'].get('mPC_heldout_primary_excl_S2',{}).get('mean_pp','?')} pp** "
      "(primary, S2 excluded) mean over "
      "2 seeds, with clean AP also positive. This is **PROVISIONAL** (2 seeds, "
      "60 epochs, `sev135`), not a result. The RGB-privilege arms (`c`, `cp`, "
      "`d`, `A2b/c`, Pilot A) are blocked on the missing E14 checkpoint; the "
      "method arm `e` and the full 100-epoch budgets have not run yet. A "
      "NVML userspace/kernel mismatch (580.196 vs 580.178) broke "
      "`nvidia-smi`, but CUDA works through libcuda/torch (6 devices, a real "
      "matmul succeeds), so GPU jobs can run; the chain guard was too strict "
      "and now tests CUDA directly. The queue is intact on disk and resumes.\n")
    A("## 1. Mission and pre-registered logic\n")
    A("**Question:** when the deployed thermal camera is degraded, which "
      "privileged teacher helps a real-time IR-only detector, and why?\n")
    A("**Theory (a test, not a discovery).** For a fixed degraded student input "
      "`Z`, a more privileged teacher is never a lower-variance target: "
      "`Var(T_P'|Z) ≥ Var(T_P|Z)` (Yang et al. 2022 already proved a related "
      "variance result). Pre-registered predictions: (i) fused ≤ capacity-matched "
      "dual-IR for a degraded student; (ii) dual-IR vs clean-IR is a capacity "
      "effect with no predicted sign; (iii) clean-IR vs degraded-view teacher "
      "is an estimation-vs-variance trade-off (sign open); (iv) teacher gain "
      "follows an inverted U in severity. Primary contrasts (Holm): `b−a`, "
      "`b−f-self`, `c−cp`, `e−b`. Title is not chosen until `b−f-self` is known.\n")
    A("**Novelty guard.** Clean-teacher KD under corruption is published "
      "(Pham 2025, JFD3, Tian). The contribution is the decomposition, the "
      "theory, its tests, and the Bayes-projected `ρ_D`-routed method.\n")
    A("## 2. Node-1 status (from its bundle)\n")
    A("* `tcorrupt` v1.0 **frozen**; `params_sha 1886c5881471…`, split "
      "`d888392d8941…`; 15 operators / 7 stages / 5 severities.\n"
      "* P3 harness reproduction **PASS**: E00 val **0.587382** (target "
      "0.58757 ±0.0005), test **0.578286** (target 0.57828 ±0.0002), paired "
      "square **0.588333**.\n"
      "* Node-1 timing: 1.663 min/epoch → **r = 0.693**; clean val eval "
      "0.79 min; pycocotools + av 18.1.1 present; TensorRT missing.\n"
      "* 53-item node-1 queue: benchmark calibration, LOSO, controls "
      "(dual-IR, YOLO12m, YOLO26s), statistics and TensorRT. See "
      "`thermalchain_node1/STATUS.md` and `BUNDLE_REPORT.md`.\n"
      "* The host `nvidia-smi`/NVML mismatch affects node-1 tooling too, but "
      "CUDA jobs can run; node-1 live state is not independently verified.\n")
    A("## 3. Node-2 status\n")
    A("* Code tree: `src/dirkd`, `scripts`, `slurm`, `tests`, docs. "
      "**40 unit tests pass**; CPU end-to-end smoke (`gt`, KD `b`, 9-ch `c`) "
      "is **READY**; E14-missing smoke is READY with one skip.\n"
      "* Portable queue: **155 items / 527.8 A100-h**; every path repo-relative; "
      "dry-run OK. Full runs are gated behind 2-epoch smokes; evals behind a "
      "dependency check.\n"
      f"* Measured on the run node: `t_node = {t.get('t_node_s','?')} s` "
      f"(epoch1 {t.get('t_epoch1_s','?')} s, epoch2 {t.get('t_epoch2_s','?')} s) "
      f"→ **r = {r:.3f}**. `t_kd` was not measured because the 9-ch smoke is "
      "blocked on E14 (`p0c/p0d`).\n")
    A("## 4. Results so far\n")
    A("Only small artifacts are in this bundle; checkpoints and per-image "
      "predictions stay on the run node.\n")
    A("\n| run | arm | seed | ep | wall_h | best val (Ultralytics) | kd/det | clean AP | mPC | held-out | held-out noS2 | L45 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for x in runs:
        A(f"| {x['name']} | {x['arm']} | {x['seed']} | {x['epochs']} | "
          f"{x['wall_h']} | {x['best_val_mAP50_95']} | "
          f"{x['kd_over_det_median']} | {x['clean_AP']} | {x['mPC']} | "
          f"{x['mPC_heldout']} | {x['mPC_heldout_primary_excl_S2']} | "
          f"{x['mPC_L45']} |")
    A("\n**Paired contrasts (percentage points; positive = b better).**\n")
    A("`gt_ident_yolo12s_s0_e10` is **INVALID** (mosaic closed at epoch 0); "
      "re-run as `gt_ident2` with `--close-mosaic 0`.\n")
    A("| contrast | metric | per-seed | mean | n |")
    A("|---|---|---|---:|---:|")
    for name, con in (("b−a", c), ("born_again−a", cba)):
        for key, rec in con["keys"].items():
            A(f"| {name} | {key} | {rec['pp_per_seed']} | {rec['mean_pp']} | {rec['n']} |")
    cp = c["keys"].get("mPC_heldout_primary_excl_S2", {})
    cc = c["keys"].get("clean_AP", {})
    A("\n**Interpretation.** On the primary held-out metric (S2 excluded), "
      f"`b−a` is **{cp.get('mean_pp','?')} pp** mean "
      f"(per seed {cp.get('pp_per_seed','?')}) and clean AP is "
      f"**{cc.get('mean_pp','?')} pp** (no clean penalty). `born_again` is "
      "indistinguishable from `a`. The B1 rule wants ≥ +1.0 pp primary "
      "held-out with no clean penalty: seed 0 passes, seed 1 is borderline, "
      "and clean AP is higher for b in both seeds. This is a promising but "
      "**PROVISIONAL** signal; the 100-epoch, 5-seed arms decide it. The `a` "
      "seed spread is about 1 pp clean, so do not treat 2-seed differences as "
      "settled. The table's `held-out` column includes S2; `held-out noS2` is "
      "the primary.\n")
    A("**Probe / MC / label streams.** Probe R²: "
      + ", ".join(f"{k} {v.get('in_fold',0):.2f}/{v.get('out_of_fold',0):.2f}"
                  for k, v in r2.items() if isinstance(v, dict))
      + f"; mosaic-leak flag **{probe.get('leak_flag')}**. "
      f"MC `V_hat` over {len(mc_vals)} cells ranges "
      f"{min(mc_vals):.2f}–{max(mc_vals):.2f} (S2 excluded per A5). "
      f"Pilot E1: matched-box watch-class disagreement "
      f"**{100*e1.get('watch_rate',float('nan')):.2f}%** → "
      f"**{e1.get('decision')}**; label-noise topic is not a confound.\n")
    A("## 5. What has *not* run (important)\n")
    A("* **No `c` / `cp` / `d` / `A2b` / `A2c` / Pilot A**: E14 is absent. "
      "The RGB-privilege test and the clean fair-KD re-test cannot be evaluated.\n"
      "* **No method arm `e`**: it is independent of E14 but the chain stopped "
      "before it ran (successor storm / nvidia-smi false negative). Its probe is "
      "fitted and healthy.\n"
      "* **No full-budget 100-ep arms** and no f1/f2/g/YOLO26 yet; only the "
      "a/b/born-again 60-ep screens completed.\n"
      "* **No gates** have been assembled; no LOCK; params are not locked. "
      "The locked test has not been scored.\n")
    A("## 6. Queue, time and current blocker\n")
    A(f"* Queue: **{queue['total']} items, {queue['a100h']:.1f} A100-h**; "
      f"status now: done {queue['done']}, pending {queue['pending']}, "
      f"blocked {queue['blocked']}. Most blocked items are the E14/dual-IR "
      "external waits plus not-yet-produced smoke/probe prerequisites.\n"
      f"* At r = {r:.3f}: full **{queue['a100h']*r/24:.1f} days**, runnable "
      f"without E14/dual-IR **{424.1*r/24:.1f} days**, E14 remainder "
      f"**{72.3*r/24:.1f} days**, `cp` **{31.2*r/24:.1f} days** (24 h links, "
      "no queue wait).\n"
      "* **GPU access is fine through CUDA.** `nvidia-smi` fails (NVML "
      "580.196 vs kernel 580.178), but `torch.cuda.is_available()` is True with "
      "6 devices, the device name resolves, and a real 64x64 matmul succeeds; "
      "other users run jobs. The chain now tests a CUDA matmul and proceeds "
      "when `nvidia-smi` fails; it exits 4 only if CUDA itself is unusable. "
      "The earlier 'outage' was a false negative from gating on nvidia-smi.\n"
      "* Secondary blockers: E14 checkpoint missing; node-1 dual-IR teacher "
      "not readable by `yash_gupta`; params/LOCK not locked.\n")
    A("## 7. Engineering incidents fixed (so they are not repeated)\n")
    A("1. exp10 KD scale bug → `total = det.sum() + bs·ramp·KD`; unit test "
      "`∂total/∂K = bs`.\n"
      "2. patched `model.criterion`, not `model.loss` (double-forward / lost "
      "preds).\n"
      "3. TriView RNG replay bug (every item reused the same draws).\n"
      "4. `fg_masks` float index crash; trainer `cfg=None` crash; class-body "
      "`rgb_yaml` shadowing.\n"
      "5. queue portability (absolute paths → repo-relative); node.env "
      "propagation; missing refs treated as external waits.\n"
      "6. PyAV missing for `T2_h264` → `check_env.py`, `p0e_deps` gate, "
      "bootstrap `--install-deps`, smoke `eval_deps`.\n"
      "7. successor storm (expired `JOB_END_EPOCH` inherited via "
      "`--export=ALL`) → unset on resubmit, fresh 24 h window, stale-end guard, "
      "NVML guard.\n"
      "8. `gt_ident` closed mosaic at epoch 0 (`close_mosaic=10` on 10 epochs) "
      "→ `--close-mosaic 0`, new `gt_ident2`.\n"
      "9. legacy 09 tests needed `PYTHONPATH=src:.`; `p0f` refreshes evidence.\n")
    A("## 8. Questions for a reviewer / superior LLM\n")
    A("1. **Is the provisional `b−a` signal strong enough to continue the full "
      "5-seed, 100-ep budget immediately when the GPU returns, or should we "
      "first run arm `e` screens to test the method?** Current evidence: "
      "+1.09 pp mean held-out (2 seeds), +0.69 pp clean, no clean penalty; "
      "seed spread ~1 pp clean.\n"
      "2. **E14 is the critical path for the paper's RGB-privilege claim.** "
      "Should node 1 retrain it before anything else, and what is the fallback "
      "if it is unavailable for more than a week (e.g., drop `c/cp` and publish "
      "a clean-teacher + method paper)?\n"
      "3. **Power.** With 2 seeds the paired contrasts look consistent, but the "
      "A3 rule asks for seed SD/MDE from the first three `a` seeds. We have two. "
      "Should the next GPU block prioritize `a` seed 2 (and b seed 2) before "
      "the 100-ep arms?\n"
      "4. **GPU access.** CUDA works via libcuda/torch while `nvidia-smi` is "
      "broken. Is a real matmul the right restart check, and should node 1 "
      "switch its smokes to the same check?\n"
      "5. **`gt_ident`** was invalid because mosaic closed at epoch 0; the new "
      "`gt_ident2` uses `--close-mosaic 0`. Is the E00-prefix check still worth "
      "the 0.3 h, and should it use E00's rect val path rather than the "
      "square-letterbox path?\n"
      "6. **Bundle scope.** We track metrics/metadata/logs in git but not "
      "checkpoints or per-image predictions. Is that sufficient for review, or "
      "do you want a separate LFS/handoff channel for selected `best.pt`?\n")
    A("## 9. Exact next commands (run node, when the torch CUDA test passes)\n")
    A("```bash\ncd ~/btp_ir\ngit pull --no-rebase\n"
      "python experiments/12_degraded_ir_distill/scripts/bootstrap_node.py \\\n"
      "    --pin-node ub --download --install-deps\n"
      "python experiments/12_degraded_ir_distill/scripts/smoke_pipeline.py\n"
      "# then, in the salloc pane:\n"
      "bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh\n```\n")
    A("## 10. File index\n")
    A("* `docs/` — STATUS, HANDOVER, README, RUN_ON_NEW_NODE, PREREG, queue.\n"
      "* `artifacts/results/` — eval/gate/pilot/MC/probe JSONs.\n"
      "* `artifacts/runs/<run>/` — DONE, args.yaml, ref_meta.json, results.csv, "
      "kd_log.csv (no weights).\n"
      "* `artifacts/logs/` — timing, tests, views tests, bootstrap, queue state.\n"
      "* `code/` — src/dirkd, scripts, slurm, tests (exact code that produced "
      "the numbers).\n"
      "* `env/` — git, python/pip, GPU/driver, node.env.\n"
      "* `metrics_summary.json`, `runs.csv`, `contrasts.json` — machine-readable.\n")
    A("## 11. Data dictionary (key fields)\n")
    A("* `mPC` / `mPC_heldout` / `mPC_L45`: pycocotools mean AP over the 15×5 "
      "grid / held-out families / severities 4–5 (`sev135` file).\n"
      "* `clean.AP`: clean val AP on the same harness.\n"
      "* `kd_over_det`: `(λ·L_KD)/det` logged every 50 iterations; expected "
      "0.05–2.0.\n"
      "* `r`: `t_node / 2.4 min` from the 2-epoch E00 timing.\n"
      "* `PROVISIONAL`: <3 seeds or within the noise floor; never a settled "
      "ranking.\n")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--existing-zip", default=str(REPO / "thermalchain_bundle_2026-12-06.zip"))
    ap.add_argument("--out", default=str(REPO / "thermalchain_bundle_2026-12-06.zip"))
    args = ap.parse_args()
    out = Path(args.out)
    old = Path(args.existing_zip)

    d = collect()
    # queue status
    items = qr.load(EXP / "slurm" / "queue_n2.yaml")
    env = qr.env_map()
    done = sum(1 for i in items if qr.resolve_path(i["done"], env).exists())
    blocked = sum(1 for i in items if qr.status_of(i, env) == "blocked")
    queue = {"total": len(items),
             "a100h": sum(i["est_a100_h"] for i in items),
             "done": done, "blocked": blocked,
             "pending": len(items) - done - blocked}
    report = build_report(d, queue)

    tmp = Path(tempfile.mkdtemp(prefix="kx7_bundle_"))
    try:
        if old.exists() and old.resolve() != out.resolve():
            with zipfile.ZipFile(old) as z:
                z.extractall(tmp)
        elif out.exists():
            with zipfile.ZipFile(out) as z:
                z.extractall(tmp)
        node2 = tmp / "thermalchain_node2"
        if node2.exists():
            shutil.rmtree(node2)
        for sub in ("docs", "artifacts/results", "artifacts/runs",
                    "artifacts/logs", "code/src/dirkd", "code/scripts",
                    "code/slurm", "code/tests", "env"):
            (node2 / sub).mkdir(parents=True, exist_ok=True)

        # docs
        for f in ("STATUS.md", "HANDOVER_2026-12-04.md", "README.md",
                  "RUN_ON_NEW_NODE.md"):
            if (EXP / f).exists():
                shutil.copy2(EXP / f, node2 / "docs" / f)
        shutil.copy2(EXP / "prereg" / "PREREG_method_v1.md",
                     node2 / "docs" / "PREREG_method_v1.md")
        shutil.copy2(EXP / "slurm" / "queue_n2.yaml",
                     node2 / "docs" / "queue_n2.yaml")
        (node2 / "SITUATION_REPORT.md").write_text(report)
        (EXP / "reports" / "SITUATION_2026-12-06.md").write_text(report)
        (node2 / "README_FIRST.md").write_text(
            "# Read me first\n\n"
            "This directory is the node-2 half of the merged bundle. Read, in "
            "order:\n\n"
            "1. `SITUATION_REPORT.md` — state, numbers, blockers, questions.\n"
            "2. `docs/STATUS.md` — live queue table and gates.\n"
            "3. `docs/HANDOVER_2026-12-04.md` — full engineering history.\n"
            "4. `metrics_summary.json`, `runs.csv`, `contrasts.json` — "
            "machine-readable numbers.\n"
            "5. `artifacts/` — eval/gate JSONs and per-run metadata.\n"
            "6. `code/` — exact code that produced the numbers.\n\n"
            "Heavy artifacts (checkpoints, per-image predictions) are not in "
            "the bundle; they stay on the run node / shared handoff.\n")
        t = d["timing"]
        rr = t.get("r")
        cp = contrast(d["runs"], "a", "b")["keys"].get(
            "mPC_heldout_primary_excl_S2", {})
        (node2 / "LLM_REVIEW_PROMPT.md").write_text(
            "You are reviewing a research project on degraded thermal-camera "
            "detection. Read `SITUATION_REPORT.md` and the JSON/CSV files in "
            "this directory, then answer the questions in section 8.\n\n"
            "Core context: an IR-only YOLO12s student sees a corrupted thermal "
            "view; a frozen privileged teacher (clean IR, or fused RGB+IR, or a "
            "capacity-matched dual-IR) may distil into it. The theory predicts "
            "that more privilege is not always a better target (variance), and "
            "the method distils only what a frozen reference can predict "
            "(Bayes projection, rho_D routing). The paper is a test of that "
            "decomposition, not a claim that clean-teacher KD works.\n\n"
            f"Measured: r={rr:.3f} (node-1 reported 0.693); queue 155 items, "
            f"{queue['a100h']:.1f} A100-h; completed a/b/born-again 60-ep "
            f"screens and evals; provisional held-out b-a = "
            f"{cp.get('pp_per_seed','?')} pp (primary, S2 excluded) "
            "(2 seeds), clean b-a = +0.67/+0.70 pp; born-again ≈ a; probe "
            "R2 0.72/0.69/0.40; E1 label disagreement 0.88% (drop topic).\n\n"
            "Blockers: E14 checkpoint missing (c/cp/d/A2/Pilot A blocked), "
            "node-1 dual-IR teacher unreadable, params not locked, and a "
            "NVML/kernel mismatch broke nvidia-smi, but CUDA works through torch "
            "(a real matmul succeeds) and other users run; the chain now tests "
            "CUDA and proceeds. The queue is intact and resumes.\n\n"
            "Answer concretely: (1) continue the 5-seed 100-ep b/a budget or "
            "first run method e screens? (2) how hard should we push for E14, "
            "and what is the fallback paper if it is unavailable? (3) is the "
            "2-seed signal enough to justify the next block, or add a/b seed 2 "
            "first? (4) what should be prioritized when the GPU returns? "
            "(5) any flaw in the provisional interpretation or the queue "
            "gating? Be specific and quantitative.")


        # machine-readable
        (node2 / "metrics_summary.json").write_text(json.dumps(d, indent=1) + "\n")
        (node2 / "contrasts.json").write_text(json.dumps(
            {"b_minus_a": contrast(d["runs"], "a", "b"),
             "born_again_minus_a": contrast(d["runs"], "a", "born_again"),
             "status": "PROVISIONAL: 60 ep, sev135, 2 seeds"}, indent=1) + "\n")
        with (node2 / "runs.csv").open("w", newline="") as f:
            keys = list(d["runs"][0].keys()) if d["runs"] else ["name"]
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in d["runs"]:
                w.writerow(r)

        # artifacts
        for p in (EXP / "results" / "eval").glob("*.json"):
            shutil.copy2(p, node2 / "artifacts" / "results" / p.name)
        for p in (EXP / "results" / "probe").glob("*.json"):
            shutil.copy2(p, node2 / "artifacts" / "results" / f"probe_{p.name}")
        for p in (EXP / "results").glob("*.json"):
            shutil.copy2(p, node2 / "artifacts" / "results" / p.name)
        for name in d["runs"]:
            src = EXP / "runs" / name["name"]
            dst = node2 / "artifacts" / "runs" / name["name"]
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("DONE", "args.yaml", "ref_meta.json", "results.csv",
                      "kd_log.csv", "code_state.json"):
                if (src / f).exists():
                    shutil.copy2(src / f, dst / f)
        for f in ("timing.json", "tests.txt", "views_tests.txt",
                  "bootstrap.json", "day0_done", "smoke_done",
                  "smoke_c_done", "deps_done", "kd_timing_done",
                  "legacy_tests_done"):
            if (EXP / "logs" / f).exists():
                shutil.copy2(EXP / "logs" / f, node2 / "artifacts" / "logs" / f)
        for f in ("queue_state.json", "crashes"):
            if (EXP / "logs" / "chain" / f).exists():
                shutil.copy2(EXP / "logs" / "chain" / f,
                             node2 / "artifacts" / "logs" / f"chain_{f}")

        # code
        for sub in ("src/dirkd", "scripts", "slurm", "tests"):
            src = EXP / sub
            dst = node2 / "code" / sub
            for p in src.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix in {
                        ".py", ".yaml", ".sbatch", ".sh"}:
                    rel = p.relative_to(src)
                    (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst / rel)

        # env / provenance
        (node2 / "env" / "python.txt").write_text(
            run([sys.executable, "-c",
                 "import sys,torch,torchvision,ultralytics,numpy,cv2,av;"
                 "print(sys.version);print('torch',torch.__version__);"
                 "print('torchvision',torchvision.__version__);"
                 "print('ultralytics',ultralytics.__version__);"
                 "print('numpy',numpy.__version__);print('cv2',cv2.__version__);"
                 "print('av',av.__version__)"]))
        (node2 / "env" / "pip_freeze.txt").write_text(
            run([sys.executable, "-m", "pip", "freeze"]))
        (node2 / "env" / "git_head.txt").write_text(
            run(["git", "-C", str(REPO), "rev-parse", "HEAD"]))
        (node2 / "env" / "git_log.txt").write_text(
            run(["git", "-C", str(REPO), "log", "--oneline", "-40"]))
        (node2 / "env" / "git_status.txt").write_text(
            run(["git", "-C", str(REPO), "status", "--short"]))
        (node2 / "env" / "cuda_test.txt").write_text(
            run([sys.executable, "-c",
                 "import torch; print('available',torch.cuda.is_available());"
                 "print('count',torch.cuda.device_count());"
                 "print(torch.cuda.get_device_name(0));"
                 "x=torch.randn(64,64,device='cuda'); y=x@x;"
                 "torch.cuda.synchronize(); print('sum',float(y.sum()))"]))
        (node2 / "env" / "nvidia_smi.txt").write_text(
            run(["nvidia-smi"])
            + "\n\n/proc/driver/nvidia/version:\n"
            + run(["cat", "/proc/driver/nvidia/version"])
            + "\n\nlibnvidia-ml:\n"
            + run(["readlink", "-f", "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1"]))
        (node2 / "env" / "node.env").write_text(
            (EXP / "logs" / "node.env").read_text()
            if (EXP / "logs" / "node.env").exists() else "")
        (node2 / "env" / "sinfo.txt").write_text(
            run(["sinfo", "-n", "ub", "-o", "%N %T %C %G %E"]))

        # ---- live cross-node snapshot (both allocations, current state) ----
        EXP11 = REPO / "experiments" / "11_thermal_corruption_bench"
        cur = tmp / "thermalchain_current"
        (cur / "node1" / "runs_meta").mkdir(parents=True, exist_ok=True)
        (cur / "node2").mkdir(parents=True, exist_ok=True)
        for f in ("STATUS.md", "slurm/queue_n1.yaml"):
            if (EXP11 / f).exists():
                (cur / "node1" / Path(f).name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(EXP11 / f, cur / "node1" / Path(f).name)
        for sub in ("reports", "results/gates", "prereg", "params"):
            src = EXP11 / sub
            if src.is_dir():
                dst = cur / "node1" / sub
                dst.mkdir(parents=True, exist_ok=True)
                for f in src.glob("*"):
                    if f.is_file() and f.suffix in {".md", ".json", ".yaml"}:
                        shutil.copy2(f, dst / f.name)
        for f in ("queue_state.json", "crashes", "ALL_DONE"):
            if (EXP11 / "logs" / "chain" / f).exists():
                shutil.copy2(EXP11 / "logs" / "chain" / f,
                             cur / "node1" / f"chain_{f}")
        for run_name in ("dualir_e14_s0", "e00fix_s0", "e00fix_s1", "e00fix_s2",
                         "yolo12m_ir_s0", "e14_rgbdrop_s0", "yolo26s_ir_s0",
                         "yolo26s_ir_s1", "yolo26s_ir_s2"):
            src = EXP11 / "runs" / run_name
            if not src.is_dir():
                continue
            dst = cur / "node1" / "runs_meta" / run_name
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("DONE", "args.yaml", "ref_meta.json", "results.csv"):
                if (src / f).exists():
                    shutil.copy2(src / f, dst / f)
        for f in (EXP11 / "results" / "eval").glob("*.json"):
            shutil.copy2(f, cur / "node1" / ("eval_" + f.name))
        for f in ("STATUS.md", "logs/timing.json", "logs/tests.txt",
                  "logs/chain/queue_state.json"):
            if (EXP / f).exists():
                shutil.copy2(EXP / f, cur / "node2" / Path(f).name)
        cur_report = EXP / "reports" / "CURRENT_BOTH_NODES_2026-12-06.md"
        if cur_report.exists():
            shutil.copy2(cur_report, cur / "CURRENT_BOTH_NODES.md")
            shutil.copy2(cur_report, tmp / "CURRENT_BOTH_NODES.md")
        (cur / "node1" / "jobs.txt").write_text(
            run(["squeue", "-u", "preetham_g", "-o",
                 "%.10i %.12j %.2t %.10M %.20R"]))
        (cur / "node2" / "jobs.txt").write_text(
            run(["squeue", "-u", "yash_gupta", "-o",
                 "%.10i %.12j %.2t %.10M %.20R"]))

        # top-level index
        top = tmp / "README_BUNDLE.md"
        top.write_text(
            "# ThermalChain bundle (node 1 + node 2)\n\n"
            "* `thermalchain_node1/` — benchmark, harness, controls, stats "
            "(original node-1 bundle, unchanged).\n"
            "* `thermalchain_node2/` — degraded-IR distillation pipeline, "
            "screens, probe/MC, queue and artifacts.\n"
            "* `thermalchain_current/` — **live snapshot of both allocations**: "
            "node-1 gates/reports/queue/run metadata, node-2 STATUS/timing/tests, "
            "and `CURRENT_BOTH_NODES.md` (read this first for the joint state).\n\n"
            "Read first: `thermalchain_node2/SITUATION_REPORT.md`, then "
            "`thermalchain_node2/docs/STATUS.md` and "
            "`thermalchain_node1/BUNDLE_REPORT.md`. Machine-readable numbers: "
            "`thermalchain_node2/metrics_summary.json`, `runs.csv`, "
            "`contrasts.json`.\n")

        # manifest
        manifest = []
        for p in sorted(tmp.rglob("*")):
            if p.is_file():
                manifest.append(f"{sha256(p)}  {p.relative_to(tmp)}  {p.stat().st_size}")
        (tmp / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n")

        if out.exists():
            shutil.copy2(out, out.with_suffix(out.suffix + ".pre_node2.bak"))
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(tmp.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(tmp))
        print(f"[bundle] wrote {out} ({out.stat().st_size/1e6:.2f} MB)")
        print(f"[bundle] node2 files: {sum(1 for p in node2.rglob('*') if p.is_file())}")
        print(f"[bundle] backup: {out}.pre_node2.bak")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
