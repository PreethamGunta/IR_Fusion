#!/usr/bin/env python3
"""decide.py — exp-15/16 rules R0, T0, R2, R-M, R1, R3 + branch (--stage auto|final|t0)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
E = EXP
DEC = E / "results" / "decide"
SHARE = Path("/home2/home/preetham_g/thermalchain_handoff")

ANCHOR_A = {0: 50.1735, 1: 49.6846}
ANCHOR_B = {0: 51.3144, 1: 50.6553}
SD0 = 0.11


def H(run: str):
    p = E / "results" / "eval" / f"{run}_val_sev135.json"
    if not p.exists():
        hits = sorted(E.glob(f"results/remote_n2/**/{run}_val_sev135.json"))
        if hits:
            p = hits[0]
        else:
            return None
    d = json.loads(p.read_text())
    v = d.get("mPC_heldout_primary_excl_S2")
    return None if v is None else 100.0 * float(v)


def T(name: str):
    p = E / "results" / "paired" / f"{name}_summary.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if "models" in d:  # paired_metrics nests per-model tables
        m = d["models"].get(name) or next(iter(d["models"].values()), {})
        d = m
    for k in ("mPC_heldout_primary_excl_S2", "mPC_heldout"):
        if k in d:
            return 100.0 * float(d[k])
    return None


def series(arm: str, seeds=(0, 1, 2)) -> dict[int, float]:
    out = {}
    for k in seeds:
        v = H(f"{arm}_yolo12s_s{k}_e60")
        if v is not None:
            out[k] = v
    return out


def paired(x, y):
    s = sorted(set(x) & set(y))
    return [x[k] - y[k] for k in s], s


def mean(v):
    return float(np.mean(v)) if v else float("nan")


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) >= 2 else float("nan")


def pass_(x, y, th):
    d, s = paired(x, y)
    return len(d) >= 2 and mean(d) >= th and all(v > 0 for v in d), mean(d), d


def flag(name, payload=None):
    DEC.mkdir(parents=True, exist_ok=True)
    f = DEC / name
    if not f.exists():
        f.write_text(json.dumps(payload or {"flag": name}, indent=1) + "\n")
    return f.exists()


def run(stage: str) -> dict:
    a = series("a"); b = series("b")
    b = b or dict(ANCHOR_B)
    out = {"stage": stage, "theta": 0.3, "sd0": SD0, "flags": {}, "verdict": {}}
    # REBASELINE resolution (prereg/REBASELINE_RULE.md): rerun b supersedes anchors iff drift
    rerun = series("b_rerun")
    if len(rerun) >= 2:
        anchor_mean = float(np.mean(list(ANCHOR_B.values())))
        if abs(float(np.mean(list(rerun.values()))) - anchor_mean) <= 0.3:
            out["verdict"]["REBASELINE_RESOLUTION"] = "anchors stand; brerun s2 = seed variance"
        else:
            b = rerun
            out["verdict"]["REBASELINE_RESOLUTION"] = "drift confirmed; rules use rerun b"
    if a and b:
        d0, _ = paired(b, a)
        sd0 = sd(d0)
        if np.isfinite(sd0) and sd0 > 0.3:
            out["theta"] = max(0.3, sd0)
            out["sd0"] = sd0
    th = out["theta"]

    # R0
    br = H("brerun_yolo12s_s2_e60")
    if br is not None and b:
        ref = mean(list(b.values()))
        r0 = abs(br - ref) <= 0.3
        out["flags"]["R0_pass" if r0 else "R0_fail"] = {"brerun_s2": br, "ref": ref}
        flag("R0_pass.flag" if r0 else "R0_fail.flag")
        if not r0:
            flag("REBASELINE.flag")
            out["verdict"]["PROVISIONAL"] = True

    # T0
    t30 = T("e30deg_s0"); ta = T("a_s0"); tb = T("a_s1")
    if t30 is not None and ta is not None and tb is not None:
        t0 = t30 >= 52.0 and t30 - mean([ta, tb]) >= 1.5
        out["flags"]["T0_pass" if t0 else "T0_fail"] = {"e30deg_s0": t30, "a_mean": mean([ta, tb])}
        flag("T0_pass.flag" if t0 else "T0_fail.flag")

    # fused arms
    flM = series("fusedLM"); flCp = series("fusedLCp"); flC = series("fusedLclean")
    be75 = series("b_e75")

    # R2 (PENDING, no flag, until some fused arm has >=2 seeds -- premature-flag fix)
    if not any(len(series(nm)) >= 2 for nm in ("fusedLclean", "fusedLM", "fusedLCp")):
        out["verdict"]["R2"] = "PENDING (<2 seeds)"
        alive = False
        fused_ready = False
    else:
        fused_ready = True
    alive = False
    for nm, x in (("fusedLclean", flC), ("fusedLM", flM), ("fusedLCp", flCp)):
        if not x:
            continue
        ok, md, _ = pass_(x, b, th)
        if ok and be75:
            if mean(paired(x, be75)[0]) >= 0.2:
                alive = True
    if fused_ready:
        out["flags"]["R2_alive" if alive else "R2_dead"] = {"alive": alive}
        flag("R2_alive.flag" if alive else "R2_dead.flag")

    # R-M (PENDING until fusedLM/fusedLCp have >=2 paired seeds)
    if flM and flCp and len(paired(flM, flCp)[0]) < 2:
        out["verdict"]["RM"] = "PENDING (<2 paired seeds)"
    if flM and flCp and len(paired(flM, flCp)[0]) >= 2:
        ok, md, _ = pass_(flM, flCp, th)
        mdC = mean(paired(flM, flC)[0]) if flC else float("nan")
        if ok and np.isfinite(mdC) and mdC >= 0.2:
            out["flags"]["RM_alive"] = {"M-Cp": md, "M-clean": mdC}
            flag("RM_alive.flag")
        elif np.isfinite(md) and md <= 0:
            out["flags"]["RM_dead"] = {"M-Cp": md}
            flag("RM_notalive.flag"); flag("RM_dead.flag")
        else:
            out["flags"]["RM_ambiguous"] = {"M-Cp": md, "M-clean": mdC}
            flag("RM_notalive.flag"); flag("RM_ambiguous.flag")

    # R1
    fh = series("fplhalf")
    if fh and b:
        ok, md, _ = pass_(fh, b, th)
        e75 = mean(paired(fh, be75)[0]) if be75 else float("nan")
        if ok and np.isfinite(e75) and e75 >= 0.2:
            out["flags"]["R1_alive"] = {"fplhalf-b": md}
            flag("R1_alive.flag")
        elif np.isfinite(md) and md <= -0.2:
            out["flags"]["R1_dead"] = {"fplhalf-b": md}
            flag("R1_notalive.flag"); flag("R1_dead.flag")
        else:
            out["flags"]["R1_ambiguous"] = {"fplhalf-b": md}
            flag("R1_notalive.flag"); flag("R1_ambiguous.flag")

    # R3
    a26 = series("a26"); b26 = series("b26")
    if a26 and b26:
        d = mean(paired(b26, a26)[0])
        r3 = "R3_primary" if d >= 0.4 else ("R3_warning" if d < 0.2 else "R3_weak")
        out["flags"][r3] = {"b26-a26": d}
        flag(r3 + ".flag")

    # branch (final only, when inputs exist)
    if stage == "final":
        ra = (DEC / "RM_alive.flag").exists()
        r1 = (DEC / "R1_alive.flag").exists()
        r2 = (DEC / "R2_alive.flag").exists()
        if ra and r2 and r1:
            br2 = "A"
        elif ra and r2:
            br2 = "B"
        elif r2:
            br2 = "C"
        elif (not r2) and r1:
            br2 = "D"
        else:
            br2 = "E"
        out["branch"] = br2
        flag(f"branch_{br2}.flag")
        (DEC / "branch.json").write_text(json.dumps({"branch": br2}, indent=1) + "\n")

    if stage == "final":  # mirror every written flag to *_final (P2 §7 / item 4)
        for f in list(DEC.glob("*.flag")):
            if not f.name.endswith("_final.flag"):
                (DEC / f"{f.stem}_final.flag").write_text(f.read_text())
        if (DEC / "branch.json").exists():
            (DEC / "branch_final.json").write_text((DEC / "branch.json").read_text())
    DEC.mkdir(parents=True, exist_ok=True)
    (DEC / f"verdict_{stage}.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    (DEC / f"verdict_{stage}.md").write_text(
        f"# decide ({stage})\n\n" + "```json\n" + json.dumps(out, indent=1, default=str) + "\n```\n")
    shutil.copytree(DEC, SHARE / "node1" / "exp15_decide", dirs_exist_ok=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["auto", "final", "t0"], default="auto")
    args = ap.parse_args()
    out = run(args.stage)
    print(json.dumps({"stage": args.stage, "flags": list(out["flags"])}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
