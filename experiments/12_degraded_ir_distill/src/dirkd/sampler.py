"""Deterministic, epoch-aware index sampler.

Ultralytics' shuffle generator restarts when a DataLoader is rebuilt (``reset``,
which the trainer calls at ``close_mosaic``) and on resume it replays the
epoch-0 order; persistent workers also never see ``dataset.epoch``.  A corrupted
view must therefore be a pure function of ``(seed, epoch, index)``, and the
sampler is what carries the epoch to the workers: indices are *encoded* as
``epoch * n + i`` and the dataset decodes them.

The sampler runs in the main process.  ``next_epoch`` is advanced once per
``__iter__`` call, which is once per training epoch.
"""
from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler

from . import tcorrupt_shim as tc


class EpochIndexSampler(Sampler[int]):
    """Yield ``epoch*n + perm[k]`` with a per-epoch deterministic permutation."""

    def __init__(self, n: int, seed: int, shuffle: bool = True) -> None:
        if int(n) <= 0:
            raise ValueError(f"n must be positive, got {n}")
        self.n = int(n)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.next_epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.next_epoch = int(epoch)

    def permutation(self, epoch: int) -> np.ndarray:
        if not self.shuffle:
            return np.arange(self.n, dtype=np.int64)
        rng = np.random.default_rng(tc.seed_for(self.seed, "order", int(epoch)))
        return rng.permutation(self.n)

    def __iter__(self):
        epoch = int(self.next_epoch)
        perm = self.permutation(epoch)
        self.next_epoch = epoch + 1
        base = epoch * self.n
        for k in range(self.n):
            yield base + int(perm[k])

    def __len__(self) -> int:
        return self.n
