"""The pre-registered arm registry (one definition, used by every script).

``teacher_role`` names *which* checkpoint the launcher should bind:

==================  ===========================================================
role                checkpoint
==================  ===========================================================
``none``            no teacher
``e00``             frozen E00 clean-IR YOLO12s (``refs/e00_ir``)
``e14``             frozen E14 fused YOLO12s  (``refs/e14_v2_100ep``)
``dual_ir``         node 1's capacity-matched dual-IR E14 (``$HANDOFF/node1``)
``yolo12m_seen``    P9: YOLO12m trained on SEEN-augmented IR (arm-a recipe)
``arm_a_seedK``     P9: seed-matched arm-a YOLO12s (self-distillation / f-self)
``arm_b_seedK``     A4: born-again control (trained arm-b student)
==================  ===========================================================

Seeds follow the final-review amendments: a/b/e and f-self get 5; c/cp get 3;
drops are ``d`` -> 1 seed and the YOLO12m teacher -> 2 seeds.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class Arm:
    id: str
    views: str
    corrupt: bool
    teacher: str | None = None
    teacher_role: str = "none"
    lambda_feat: float = 0.0
    lambda_score: float = 0.0
    lambda_box: float = 0.0
    probe: bool = False
    rho_mode: str = "bayes"
    placebo: bool = False
    decomposed: bool = False
    feat_levels: tuple | None = None
    feat_decay: bool = False
    lambda_pres: float = 0.25
    lambda_comp: float = 0.50
    seeds: tuple = (0,)
    screen_epochs: int = 60
    full_epochs: int = 100
    notes: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


_FULL = dict(lambda_feat=1.0, lambda_score=0.5, lambda_box=0.5)
_SCORE_BOX = dict(lambda_score=0.5, lambda_box=0.5)

ARMS: dict[str, Arm] = {
    # -- controls --------------------------------------------------------
    "gt": Arm("gt", "c", False, seeds=(0, 1, 2),
              notes="in-trainer E00 replica; clean IR, no corruption, no KD"),
    "a": Arm("a", "c", True, seeds=(0, 1, 2, 3, 4),
             notes="augmentation-only baseline (decisive)"),
    # -- privileged teachers --------------------------------------------
    "b": Arm("b", "cc", True, teacher="clean_ir", teacher_role="e00",
             seeds=(0, 1, 2, 3, 4), **_FULL,
             notes="clean-IR teacher on IR_clean"),
    "c": Arm("c", "ccr", True, teacher="fused", teacher_role="e14",
             seeds=(0, 1, 2), **_FULL,
             notes="fused RGB+IR teacher on [IR_clean|RGB]"),
    "cp": Arm("cp", "cc", True, teacher="dual_ir", teacher_role="dual_ir",
              seeds=(0, 1, 2), **_FULL,
              notes="capacity-matched dual-IR teacher [IR_clean|IR_clean]"),
    "e": Arm("e", "cc", True, teacher="clean_ir", teacher_role="e00",
             probe=True, rho_mode="bayes", seeds=(0, 1, 2, 3, 4), **_FULL,
             notes="Bayes-projected, rho_D-routed KD (a-priori teacher = b)"),
    # -- non-privileged teachers ----------------------------------------
    "f1": Arm("f1", "c", True, teacher="degraded", teacher_role="yolo12m_seen",
              seeds=(0, 1), **_FULL,
              notes="SEEN-aug YOLO12m teacher on IR_corrupt"),
    "f2": Arm("f2", "c", True, teacher="degraded", teacher_role="arm_a_seed{seed}",
              seeds=(0, 1, 2, 3, 4), **_FULL,
              notes="seed-matched arm-a 12s teacher (f-self, self-distillation)"),
    # -- ablations -------------------------------------------------------
    "d": Arm("d", "ccr", True, teacher="fused", teacher_role="e14",
             decomposed=True, seeds=(0,), lambda_pres=0.25, lambda_comp=0.50,
             notes="DecomposedKDScaled (repaired exp10 full-Delta); 1 seed"),
    "g": Arm("g", "cc", True, teacher="clean_ir", teacher_role="e00",
             lambda_feat=1.0, feat_levels=(1,), seeds=(0, 1, 2),
             notes="CLEAN-KD (Pham) recipe: feature KD at P4 only"),
    # -- amendment A2 / A4 ----------------------------------------------
    "placebo": Arm("placebo", "cc", True, teacher="clean_ir", teacher_role="e00",
                   placebo=True, seeds=(0, 1), **_FULL,
                   notes="arm b with teacher targets rolled across the batch"),
    "born_again": Arm("born_again", "c", True, teacher="degraded",
                      teacher_role="arm_b_seed{seed}", seeds=(0, 1, 2), **_FULL,
                      notes="A4: student distilled from a trained arm-b student"),
    "u_eccv": Arm("u_eccv", "cc", True, teacher="clean_ir", teacher_role="e00",
                  probe=True, rho_mode="uncertainty", lambda_feat=1.0,
                  seeds=(0, 1, 2),
                  notes="A4: our re-implementation of uncertainty-weighted "
                        "self-feature distillation (up-weights hard regions)"),
    # -- clean-data fair-KD re-test (P2) --------------------------------
    "A2b": Arm("A2b", "ccr", False, teacher="fused", teacher_role="e14",
               lambda_feat=1.0, feat_decay=True, seeds=(0, 1, 2),
               notes="clean student; feature KD weighted by (1 - epoch/epochs)"),
    "A2c": Arm("A2c", "ccr", False, teacher="fused", teacher_role="e14",
               seeds=(0, 1, 2), **_SCORE_BOX,
               notes="clean student; score + box KD only"),
    "A2d": Arm("A2d", "cc", False, teacher="clean_ir", teacher_role="e00",
               seeds=(0, 1, 2), **_SCORE_BOX,
               notes="born-again control: clean student, score + box only"),
}

#: Amendment A4/A2 names that are aliases rather than separate models.
ALIASES = {"f-self": "f2", "fself": "f2", "eccv22": "u_eccv"}


def get_arm(arm_id: str) -> Arm:
    key = ALIASES.get(arm_id, arm_id)
    if key not in ARMS:
        raise KeyError(f"unknown arm {arm_id!r}; known: {sorted(ARMS)}")
    return ARMS[key]


def resolve_teacher_role(role: str, seed: int) -> str:
    return role.format(seed=int(seed))


__all__ = ["Arm", "ARMS", "ALIASES", "get_arm", "resolve_teacher_role"]
