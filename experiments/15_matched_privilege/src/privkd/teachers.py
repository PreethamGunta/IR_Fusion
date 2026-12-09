"""privkd.teachers — soft-label and backbone-level fused teachers.

``SoftLabelTeacher`` is the production path (frozen, eval, returns head + feats).
``BackboneFusedTeacher`` is the diagnostic path (per-level delta_rgb under a
NoCross pass); its NoCross patch is best-effort and must be verified on the real
``FuseGATLocal`` before relying on D2/Gate-B-lite.
"""
from __future__ import annotations

import contextlib

import torch

from dirkd.teachers import FusedTeacher, build_teacher


class SoftLabelTeacher:
    def __init__(self, ckpt, kind: str = "fused", device="cpu"):
        self.t = build_teacher(kind, ckpt, device=device)
        self.t.model.eval()
        for p in self.t.model.parameters():
            p.requires_grad_(False)

    @property
    def channels(self):
        return self.t.channels

    def to(self, dev):
        self.t.model.to(dev)
        return self

    def eval(self):
        self.t.model.eval()
        return self

    def __call__(self, img, _capture=True):
        with torch.no_grad():
            return self.t(img, _capture=_capture)


@contextlib.contextmanager
def NoCross(model):
    """Best-effort: drop RGB->IR cross edges by patching each FuseGATLocal."""
    patched = []

    def _wrap(mod):
        orig = mod._build_edges

        def nocr(h_ir, h_rgb, H, W):
            src, valid, dy, dx = orig(h_ir, h_rgb, H, W)
            # RGB ids are >= H*W; zero their validity (no cross contribution)
            v = valid.clone()
            v[..., src >= H * W] = False
            return src, v, dy, dx

        mod._build_edges = nocr
        patched.append((mod, orig))

    for m in model.modules():
        if m.__class__.__name__ == "FuseGATLocal":
            _wrap(m)
    try:
        yield
    finally:
        for mod, orig in patched:
            mod._build_edges = orig


class BackboneFusedTeacher(FusedTeacher):
    """FusedTeacher returning ``ir_bb``/``delta``/``delta_rgb`` per level."""

    def __init__(self, ckpt, device="cpu"):
        super().__init__(ckpt, device=device)
        self._anchors = []
        for m in self.model.modules():
            if m.__class__.__name__ == "FuseGATLocal":
                self._anchors.append(m)
        self._ir_bb = {}

    def __call__(self, paired, want_rgb=False, _capture=True):
        out = super().__call__(paired, _capture=_capture)
        # FusedTeacher sets last_delta on each fuse module; expose it as a list
        deltas = [getattr(m, "last_delta", None) for m in self._anchors]
        out["delta"] = deltas
        if want_rgb:
            with NoCross(self.model):
                out2 = super().__call__(paired, _capture=_capture)
            out["delta_rgb"] = [d - d2 if d is not None and d2 is not None else None
                                for d, d2 in zip(deltas, out2.get("delta", []))]
        return out
