"""Dual-IR and RGB-dropout controls, built on the untouched 09 V2 pipeline.

Two views are provided for the privilege-decomposition pilots:

``irir``
    IR in both streams.  The second stream receives an independent
    photometric jitter (V/contrast) drawn from a *local* generator keyed by
    (seed, epoch, index), so resume is deterministic and the global RNGs are
    untouched.

``pair_rgbdrop``
    The real RGB stream, but with probability ``p`` replaced by zeros, a
    Gaussian blur (sigma 3) or a 16 px shift, chosen locally.

The wrapper is installed by swapping ``ds.__class__`` to a module-level
subclass (so DataLoader workers can pickle it) rather than editing 09.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import cv2

# The 09 pipeline is imported read-only. Resolve it from the repo root so this
# module works even when the caller has not added 09/src to sys.path (this was
# the P1b ModuleNotFoundError: gfdata).
EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
for _p in (str(EXP / "src"), str(EXP09 / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gfdata.unified_v2 import UnifiedV2Dataset  # noqa: E402
from tcorrupt import seed_for  # noqa: E402


class _DualBase(UnifiedV2Dataset):
    mode: str = "irir"
    p_drop: float = 0.3
    seed: int = 0
    # NB: do not shadow UnifiedV2Dataset.epoch -- it is a property that keeps
    # both child datasets in step and the trainer sets it every epoch.

    def __getstate__(self):
        st = super().__getstate__()
        st.update(mode=self.mode, p_drop=self.p_drop, seed=self.seed)
        return st

    def __setstate__(self, state):
        super().__setstate__(state)
        object.__setattr__(self, "mode", state.get("mode", "irir"))
        object.__setattr__(self, "p_drop", state.get("p_drop", 0.3))
        object.__setattr__(self, "seed", state.get("seed", 0))

    def _rng(self, index: int) -> np.random.Generator:
        return np.random.default_rng(
            seed_for(int(self.seed), int(self.epoch), int(index), "dual"))

    def __getitem__(self, index: int):
        out = super().__getitem__(index)          # pair modality: [IR | RGB]
        img = out["img"]
        assert img.shape[0] == 6, "dual controls need a 6-channel pair"
        ir = img[:3].float()
        rng = self._rng(index)
        if self.mode == "irir":
            scale = 0.85 + 0.30 * float(rng.random())
            shift = (float(rng.random()) - 0.5) * 12.0
            rgb = torch.clamp(ir * scale + shift, 0, 255)
        elif self.mode == "pair_rgbdrop":
            rgb = img[3:6].float().clone()
            if float(rng.random()) < self.p_drop:
                choice = int(rng.integers(0, 3))
                if choice == 0:
                    rgb = torch.zeros_like(rgb)
                elif choice == 1:
                    arr = rgb.permute(1, 2, 0).numpy().astype(np.uint8)
                    arr = np.stack([cv2.GaussianBlur(arr[..., c], (0, 0), 3.0)
                                    for c in range(3)], -1)
                    rgb = torch.from_numpy(arr).permute(2, 0, 1).float()
                else:
                    rgb = torch.roll(rgb, shifts=(16, 16), dims=(1, 2))
        else:
            raise ValueError(self.mode)
        out["img"] = torch.cat([img[:3], rgb.to(img.dtype)], 0)
        return out


class DualIRDataset(_DualBase):
    mode = "irir"


class PairRgbDropDataset(_DualBase):
    mode = "pair_rgbdrop"


def install_dual_ir(mode: str = "irir", p_drop: float = 0.3,
                    seed: int = 0) -> None:
    """Monkeypatch ``make_dataset_v2`` so the 09 launcher returns our view.

    The launcher imports the function inside ``main``; patching the module
    before ``runpy`` therefore affects it without editing experiment 09.
    """
    import gfdata.unified_v2 as uv2

    if getattr(uv2, "_tc_dual_installed", False):
        return
    original = uv2.make_dataset_v2
    cls = DualIRDataset if mode == "irir" else PairRgbDropDataset

    def make_dataset_v2_dual(*args, **kwargs):
        ds = original(*args, **kwargs)
        if isinstance(ds, UnifiedV2Dataset):
            ds.__class__ = cls
            ds.p_drop = float(p_drop)
            ds.seed = int(seed)
        return ds

    uv2.make_dataset_v2 = make_dataset_v2_dual
    uv2._tc_dual_installed = True
