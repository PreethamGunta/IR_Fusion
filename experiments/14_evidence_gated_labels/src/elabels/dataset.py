"""Gated dataset: encode per-box evidence levels into the class channel."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from dirkd import tcorrupt_shim as tc
from dirkd.views import SYNC_ATOL, CorruptibleYOLODataset, PairSyncError, TriViewDataset

from . import NC
from .gate import IGNORE, decide_levels, encode_cls


def _pixel_boxes(label: dict):
    """GT boxes of a freshly loaded label as pixel xyxy.

    Ultralytics 8.4.138 stores the boxes on ``label["instances"].bboxes``
    (normalized xywh) at this pipeline stage; ``label["bboxes"]`` is only
    populated by the later collate transform.  Prefer ``instances.bboxes`` and
    fall back to ``label["bboxes"]``.
    """
    b = None
    inst = label.get("instances")
    if inst is not None:
        b = getattr(inst, "bboxes", None)
    if b is None:
        b = label.get("bboxes")
    if b is None or len(b) == 0:
        return None
    h, w = label["img"].shape[:2]
    arr = np.asarray(b, dtype=np.float64).reshape(-1, 4).copy()
    xyxy = np.empty_like(arr)
    xyxy[:, 0] = (arr[:, 0] - arr[:, 2] / 2.0) * w
    xyxy[:, 1] = (arr[:, 1] - arr[:, 3] / 2.0) * h
    xyxy[:, 2] = (arr[:, 0] + arr[:, 2] / 2.0) * w
    xyxy[:, 3] = (arr[:, 1] + arr[:, 3] / 2.0) * h
    return xyxy.tolist()


class GatedYOLODataset(CorruptibleYOLODataset):
    """``CorruptibleYOLODataset`` that encodes a gate level into ``cls``."""

    policy: str = "plain"
    d_star: float = 2.5
    nc: int = NC
    stats_dir: str | None = None
    stats_every: int = 10

    def _recompute_spec(self, j: int, ctx):
        epoch, main_i, slot = int(ctx[0]), int(ctx[1]), int(ctx[2])
        if not self.corrupt_enabled:
            return [], epoch, main_i, slot
        stem = Path(self.im_files[j]).stem
        if self.probe_mode:
            rng = np.random.default_rng(tc.seed_for(999, "probe", stem, epoch))
            spec = tc.sample_train_spec(rng, self.families or tc.SEEN,
                                        p_clean=0.0, max_chain=self.max_chain)
        elif self.encoded:
            rng = np.random.default_rng(
                tc.seed_for(self.seed, "train", epoch, main_i, int(j), slot))
            spec = tc.sample_train_spec(rng, self.families or tc.SEEN,
                                        p_clean=self.p_clean,
                                        max_chain=self.max_chain)
        else:
            spec = tc.eval_spec(stem, self.val_protocol)
        return spec, epoch, main_i, slot

    def get_image_and_label(self, j: int) -> dict:
        ctx = getattr(self, "_ctx", None) or [0, int(j), 0]
        spec, epoch, main_i, slot = self._recompute_spec(int(j), ctx)
        label = super().get_image_and_label(j)
        boxes = _pixel_boxes(label)
        img = label["img"]
        gray = img[..., 0] if getattr(img, "ndim", 0) == 3 else img
        prng = np.random.default_rng(
            tc.seed_for(self.seed, "gate", epoch, main_i, int(j), slot))
        levels, d_fast = decide_levels(self.policy, gray, boxes, spec,
                                       self.d_star, prng)
        label["cls"] = encode_cls(label["cls"], levels, self.nc)
        self._maybe_stats(epoch, j, slot, spec, levels, d_fast)
        return label

    def _maybe_stats(self, epoch, j, slot, spec, levels, d_fast) -> None:
        if not self.stats_dir:
            return
        self._stats_n = getattr(self, "_stats_n", 0) + 1
        if self._stats_n % int(self.stats_every) != 0:
            return
        try:
            d = Path(self.stats_dir)
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"w{os.getpid()}.csv"
            new = not p.exists()
            n = int(len(levels))
            n_ign = int((levels == IGNORE).sum())
            n_soft = int(((levels > 0) & (levels < IGNORE)).sum())
            sev = int(max((s for _, s in spec), default=0)) if spec else 0
            med = float(np.median(d_fast)) if n else float("nan")
            with open(p, "a") as f:
                if new:
                    f.write("epoch,j,slot,sev,n,n_ignored,n_soft,median_d_fast\n")
                f.write(f"{epoch},{j},{slot},{sev},{n},{n_ign},{n_soft},{med:.6g}\n")
        except Exception:
            pass  # never fail training on a stats error


class GatedTriView(TriViewDataset):
    """``TriViewDataset`` whose sync check compares ``cls`` modulo ``nc``."""

    @staticmethod
    def _assert_sync(a: dict, b: dict, code: int) -> None:
        problems = []
        if tuple(a["img"].shape) != tuple(b["img"].shape):
            problems.append(f"img {tuple(a['img'].shape)} vs {tuple(b['img'].shape)}")
        ba, bb = a["bboxes"], b["bboxes"]
        if tuple(ba.shape) != tuple(bb.shape):
            problems.append(f"bbox count {tuple(ba.shape)} vs {tuple(bb.shape)}")
        elif ba.numel() and not torch.allclose(ba.float(), bb.float(),
                                               atol=SYNC_ATOL, rtol=0):
            problems.append(f"bbox divergence max|d|="
                            f"{float((ba - bb).abs().max()):.3g}")
        if tuple(a["cls"].shape) != tuple(b["cls"].shape):
            problems.append("cls shape divergence")
        elif a["cls"].numel():
            ca = torch.remainder(a["cls"], NC)
            cb = torch.remainder(b["cls"], NC)
            if not torch.equal(ca, cb):
                problems.append("cls divergence (mod nc)")
        if a.get("ratio_pad") != b.get("ratio_pad"):
            problems.append(f"ratio_pad {a.get('ratio_pad')} vs {b.get('ratio_pad')}")
        if problems:
            raise PairSyncError(
                f"view desynchronisation at encoded index {code}: "
                + "; ".join(problems))


def attach_gating(tri_view, *, policy: str, d_star: float, nc: int = NC,
                  stats_dir: str | None = None):
    """Turn a ``TriViewDataset`` into a gated one (in place)."""
    tri_view.__class__ = GatedTriView
    child = tri_view._children[0]
    child.__class__ = GatedYOLODataset
    child.policy = str(policy)
    child.d_star = float(d_star)
    child.nc = int(nc)
    child.stats_dir = stats_dir
    child.stats_every = 10
    return tri_view
