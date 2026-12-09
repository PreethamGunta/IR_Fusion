"""Pre-registered exp-15/16 arms (reuse the frozen ``dirkd.arms.Arm`` fields).

``ARM_TRAINER`` selects which trainer a run uses: ``"dirkd"`` = the unchanged
experiment-12 path (P0 controls; R0 depends on this), ``"priv"`` = the new
``PrivKDTrainer``.
"""
from __future__ import annotations

from dirkd.arms import Arm

_FULL = dict(lambda_feat=1.0, lambda_score=0.5, lambda_box=0.5)

PRIV_ARMS: dict[str, Arm] = {
    # -- Phase 1 / P0 controls (dirkd path) ------------------------------
    "a26": Arm("a26", "c", True, seeds=(0, 1), screen_epochs=60,
               full_epochs=60, notes="exp-12 arm a, YOLO26s student"),
    "brerun": Arm("brerun", "cc", True, teacher="clean_ir", teacher_role="e00",
                  seeds=(2,), screen_epochs=60, full_epochs=60, **_FULL,
                  notes="exp-12 arm b exactly, seed 2 (R0 drift)"),
    "b_e75": Arm("b_e75", "cc", True, teacher="clean_ir", teacher_role="e00",
                 seeds=(0, 1), screen_epochs=75, full_epochs=75, **_FULL,
                 notes="equal-compute control, 75 epochs"),
    "bnoP5": Arm("bnoP5", "cc", True, teacher="clean_ir", teacher_role="e00",
                 seeds=(0, 1), screen_epochs=60, full_epochs=60,
                 feat_levels=(0, 1), **_FULL,
                 notes="feature KD at P3+P4 only (no unrealisable P5)"),
    # -- Phase 3 / decision arms (priv path) -----------------------------
    "fusedLM": Arm("fusedLM", "ccr", True, teacher="fused", teacher_role="e14",
                   seeds=(0, 1), screen_epochs=60, full_epochs=60, **_FULL,
                   notes="A1: E30-deg teacher, matched degraded IR"),
    "fusedLCp": Arm("fusedLCp", "ccr", True, teacher="fused", teacher_role="e14",
                    seeds=(0, 1), screen_epochs=60, full_epochs=60, **_FULL,
                    notes="A2: same E30-deg weights, clean IR input"),
    "fusedLclean": Arm("fusedLclean", "ccr", True, teacher="fused",
                       teacher_role="e14", seeds=(0, 1), screen_epochs=60,
                       full_epochs=60, **_FULL,
                       notes="E30 clean-trained teacher, clean IR (conventional)"),
    "fusedLM0": Arm("fusedLM0", "ccr", True, teacher="fused", teacher_role="e14",
                    seeds=(0,), screen_epochs=60, full_epochs=60, **_FULL,
                    notes="clean E30 fed matched input (diagnostic)"),
    "fusedLMe10": Arm("fusedLMe10", "ccr", True, teacher="fused",
                      teacher_role="e10", seeds=(0, 1), screen_epochs=60,
                      full_epochs=60, **_FULL,
                      notes="B1 fallback: E10-deg matched"),
    "fplhalf": Arm("fplhalf", "c", True, teacher="clean_ir", teacher_role="e00",
                   seeds=(0, 1), screen_epochs=60, full_epochs=60, **_FULL,
                   notes="FPL-half: E00 sees the same omega at severity//2"),
    "fplquarter": Arm("fplquarter", "c", True, teacher="clean_ir",
                      teacher_role="e00", seeds=(0, 1), screen_epochs=60,
                      full_epochs=60, **_FULL,
                      notes="FPL-quarter: severity//4"),
    "fplhalfF": Arm("fplhalfF", "ccr", True, teacher="clean_ir",
                    teacher_role="e00", seeds=(0, 1), screen_epochs=60,
                    full_epochs=60, **_FULL,
                    notes="FPL-half + best fused arm"),
    "b26": Arm("b26", "cc", True, teacher="clean_ir", teacher_role="e00",
               seeds=(0, 1), screen_epochs=60, full_epochs=60, **_FULL,
               notes="YOLO26s student (BoxKDX)"),
    "cmpfull": Arm("cmpfull", "ccr", True, teacher="fused", teacher_role="e14",
                   seeds=(0, 1), screen_epochs=60, full_epochs=60, **_FULL,
                   notes="CMP-full: fusedL + IR graph proxy"),
    "rrglite": Arm("rrglite", "ccr", True, teacher="fused", teacher_role="e14",
                   seeds=(0,), screen_epochs=40, full_epochs=40, **_FULL,
                   notes="RRG-lite teacher fine-tune"),
    "convgatelite": Arm("convgatelite", "ccr", True, teacher="fused",
                        teacher_role="e14", seeds=(0,), screen_epochs=40,
                        full_epochs=40, **_FULL,
                        notes="ConvGate-lite teacher fine-tune"),
    "convproxy": Arm("convproxy", "ccr", True, teacher="fused",
                     teacher_role="e14", seeds=(0,), screen_epochs=60,
                     full_epochs=60, **_FULL,
                     notes="CMP with conv proxy"),
    "fplrouted": Arm("fplrouted", "ccr", True, teacher="clean_ir",
                     teacher_role="e00", seeds=(0,), screen_epochs=60,
                     full_epochs=60, **_FULL,
                     notes="FPL-routed (R1 alive)"),
}

ARM_TRAINER: dict[str, str] = {
    "a26": "dirkd", "brerun": "dirkd", "b_e75": "dirkd", "bnoP5": "dirkd",
}


def trainer_for(arm_id: str) -> str:
    return ARM_TRAINER.get(arm_id, "priv")


def get_arm(arm_id: str):
    from dirkd.arms import get_arm as _dirkd_get

    if arm_id in PRIV_ARMS:
        return PRIV_ARMS[arm_id]
    return _dirkd_get(arm_id)


#: per-arm PrivKDTrainer configuration (views, E00 input, fused teacher input).
#: ``fused_ckpt`` None means "resolved by the launcher" (teacher fine-tune or refs).
PRIV_CFG: dict[str, dict] = {
    "fusedLM": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                "teacher_ir_input": "matched", "fused_role": "e30deg"},
    "fusedLCp": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                 "teacher_ir_input": "clean", "fused_role": "e30deg"},
    "fusedLclean": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                    "teacher_ir_input": "clean", "fused_role": "e30"},
    "fusedLM0": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                 "teacher_ir_input": "matched", "fused_role": "e30"},
    "fusedLMe10": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                   "teacher_ir_input": "matched", "fused_role": "e10deg"},
    "fplhalf": {"view_names": ("deg", "rep2"), "e00_input": "rep2",
                "teacher_ir_input": None},
    "fplquarter": {"view_names": ("deg", "rep4"), "e00_input": "rep4",
                   "teacher_ir_input": None},
    "fplhalfF": {"view_names": ("deg", "rep2", "clean", "rgb"),
                 "e00_input": "rep2", "teacher_ir_input": "matched",
                 "fused_role": "best"},
    "b26": {"view_names": ("deg", "clean"), "e00_input": "clean",
            "teacher_ir_input": None},
    "cmpfull": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                "teacher_ir_input": "matched", "fused_role": "e30deg",
                "proxy_kind": "graph"},
    "convproxy": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                  "teacher_ir_input": "matched", "fused_role": "e30deg",
                  "proxy_kind": "conv"},
    "rrglite": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                "teacher_ir_input": "matched", "fused_role": "rrg"},
    "convgatelite": {"view_names": ("deg", "clean", "rgb"), "e00_input": "clean",
                     "teacher_ir_input": "matched", "fused_role": "convgate"},
    "fplrouted": {"view_names": ("deg", "rep2", "clean", "rgb"),
                  "e00_input": "rep2", "teacher_ir_input": "matched",
                  "fused_role": "best"},
}
