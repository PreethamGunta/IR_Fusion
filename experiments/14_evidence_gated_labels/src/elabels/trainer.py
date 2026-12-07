"""GatedTrainer: the experiment-12 KD trainer with evidence-gated labels."""
from __future__ import annotations

from pathlib import Path

from dirkd.trainer import DegradedKDTrainer

from . import NC
from .dataset import attach_gating
from .gate import decode_cls
from .loss import WeightedDetectionLoss


class GatedTrainer(DegradedKDTrainer):
    """``DegradedKDTrainer`` that gates the student's training labels."""

    policy: str = "plain"
    d_star: float = 2.5
    nc: int = NC

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            attach_gating(ds, policy=self.policy, d_star=self.d_star,
                          nc=self.nc,
                          stats_dir=str(Path(self.save_dir) / "gate_stats"))
        return ds

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if "cls" in batch:
            cls, lvl = decode_cls(batch["cls"], self.nc)
            batch["cls"] = cls
            batch["level"] = lvl
        return batch

    def _activate_kd(self):
        live = getattr(self.model, "_orig_mod", self.model)
        live.criterion = WeightedDetectionLoss(live)  # becomes the "stock" criterion
        super()._activate_kd()
