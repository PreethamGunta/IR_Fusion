"""X17 whitening fine-tune dataset/trainer (H2 second half)."""
from __future__ import annotations

import numpy as np
from ultralytics.data.dataset import YOLODataset

from dirkd import tcorrupt_shim as tc
from dirkd.trainer import DegradedKDTrainer
from dirkd.views import CorruptibleYOLODataset

from . import observer_noise


class NoiseYOLODataset(CorruptibleYOLODataset):
    """Corruptible dataset that, instead of tcorrupt, adds observer noise."""

    noise_kind: str = "CS"
    sigma_star: float = 8.0
    p_noise: float = 0.5

    def get_image_and_label(self, j: int) -> dict:
        label = YOLODataset.get_image_and_label(self, j)  # skip tcorrupt
        ctx = getattr(self, "_ctx", None) or [0, int(j), 0]
        epoch, main_i, slot = int(ctx[0]), int(ctx[1]), int(ctx[2])
        ctx[2] = slot + 1
        if self.noise_kind == "none":
            return label
        rng = np.random.default_rng(
            tc.seed_for(self.seed, "noise", epoch, main_i, int(j), slot))
        if float(rng.random()) < float(self.p_noise):
            sigma = float(rng.uniform(0.5 * self.sigma_star, 2.0 * self.sigma_star))
            img = np.array(label["img"], copy=True)
            label["img"] = observer_noise.add_noise(
                img, self.noise_kind, sigma, seed=int(rng.integers(2 ** 31)))
        return label


class NoiseTrainer(DegradedKDTrainer):
    """``DegradedKDTrainer`` whose training view is swapped to ``NoiseYOLODataset``."""

    views = "c"
    corrupt = False
    teacher_kind = None
    noise_kind: str = "CS"
    sigma_star: float = 8.0
    p_noise: float = 0.5

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            child = ds._children[0]
            child.__class__ = NoiseYOLODataset
            child.noise_kind = self.noise_kind
            child.sigma_star = float(self.sigma_star)
            child.p_noise = float(self.p_noise)
        return ds
