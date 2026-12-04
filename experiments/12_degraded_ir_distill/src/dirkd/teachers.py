"""Frozen teacher access shared by every distillation arm.

Every teacher is loaded in **eval** mode, in **fp32**, with
``requires_grad=False``; it is never part of the student checkpoint.  A forward
returns

* ``feats``  the inputs of ``Detect`` (the P3-P5 neck outputs),
* ``head``   the raw head dict ``{"boxes": [B,4*reg_max,A], "scores": [B,nc,A]}``,
* for fused teachers also ``ir`` / ``delta`` (the E14/E30 decomposition that
  arm (d)'s ``DecomposedKDScaled`` needs).

The head dict is the *training* head output.  ``decode_head`` turns it back into
detections with the stock decoder + NMS; ``tests/test_dirkd.py`` checks that
this reproduces ``YOLO.predict`` (box IoU > 0.99 and the same count), so a
teacher used for KD is provably the same function the paper reports.
"""
from __future__ import annotations

from pathlib import Path

import torch

from . import tcorrupt_shim as tc  # noqa: F401  (keeps the contract importable)


class TeacherError(RuntimeError):
    pass


class BaseTeacher:
    kind = "base"
    in_channels = 3

    def __init__(self, ckpt: str | Path, device: str | torch.device = "cpu",
                 fp16: bool = False, verbose: bool = False) -> None:
        from ultralytics import YOLO

        ckpt = Path(ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(f"teacher checkpoint not found: {ckpt}")
        model = YOLO(str(ckpt)).model
        model.float()
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model.to(device)
        self.device = torch.device(device)
        self.fp16 = bool(fp16)
        self.ckpt = ckpt
        self._feats: list[torch.Tensor] | None = None
        self._head: dict | None = None
        detect = model.model[-1]
        self._hooks = [
            detect.register_forward_pre_hook(self._feat_hook),
            detect.register_forward_hook(self._head_hook),
        ]
        # channel count of the Detect inputs (one dummy forward)
        with torch.no_grad():
            was = model.training
            model.eval()
            self.model._predict_once(torch.zeros(
                1, self.in_channels, 320, 320, device=self.device))
            model.train(was)
        if self._feats is None:
            raise TeacherError("teacher Detect inputs were not captured")
        self.channels = [int(f.shape[1]) for f in self._feats]

    # hooks ---------------------------------------------------------------
    def _feat_hook(self, _m, inputs) -> None:
        self._feats = list(inputs[0]) if isinstance(inputs, (list, tuple)) else [inputs[0]]

    def _head_hook(self, _m, _inputs, output) -> None:
        if isinstance(output, tuple):  # eval: (y, preds)
            output = output[1]
        self._head = output

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    @property
    def reg_max(self) -> int:
        return int(self.model.model[-1].reg_max)

    @property
    def nc(self) -> int:
        return int(self.model.model[-1].nc)

    @property
    def stride(self) -> list[float]:
        return [float(s) for s in self.model.model[-1].stride]

    def _forward_features(self, img: torch.Tensor) -> dict:
        self._feats = None
        self._head = None
        self.model._predict_once(img)
        if self._feats is None or self._head is None:
            raise TeacherError("teacher forward did not populate features/head")
        return {"feats": self._feats, "head": self._head}

    @torch.no_grad()
    def __call__(self, img: torch.Tensor, _capture: bool = True) -> dict:
        img = img.float()
        out = self._forward_features(img)
        return out


class StockTeacher(BaseTeacher):
    """A stock 3-channel detector: E00 (clean IR) or a degraded-view teacher."""

    kind = "clean_ir"
    in_channels = 3


class FusedTeacher(BaseTeacher):
    """An IR-anchored GF-YOLO (E14 / E30): ``fused = ir + delta`` at P3-P5."""

    kind = "fused"
    in_channels = 6

    def __init__(self, ckpt, device="cpu", fp16=False, verbose=False) -> None:
        super().__init__(ckpt, device=device, fp16=fp16, verbose=verbose)
        self.fuse_modules = [m for m in self.model.model if getattr(m, "is_fuse", False)]
        if len(self.fuse_modules) != 3:
            raise TeacherError(
                f"expected 3 fuse modules in {ckpt}, found {len(self.fuse_modules)}")
        self.anchor_idx = [int(m.f[0]) for m in self.fuse_modules]
        self.base_channels = [int(m.C) for m in self.fuse_modules]

    @torch.no_grad()
    def __call__(self, paired: torch.Tensor, _capture: bool = True) -> dict:
        if paired.ndim != 4 or paired.shape[1] != 6:
            raise ValueError(f"fused teacher expects [B,6,H,W], got {tuple(paired.shape)}")
        out = self._forward_features(paired.float())
        ir = [out["feats"][k] for k in range(len(self.fuse_modules))]
        delta = []
        for m in self.fuse_modules:
            if m.last_delta is None:
                raise TeacherError("fuse module did not store last_delta")
            delta.append(m.last_delta)
        out["ir"] = ir
        out["delta"] = delta
        return out


class DualIRTeacher(FusedTeacher):
    """Capacity control: the same fused architecture fed ``[IR_clean|IR_clean]``."""

    kind = "dual_ir"
    in_channels = 6

    def __call__(self, clean_ir: torch.Tensor) -> dict:
        if clean_ir.ndim != 4:
            raise ValueError(f"expected [B,3,H,W], got {tuple(clean_ir.shape)}")
        if clean_ir.shape[1] == 3:
            paired = torch.cat([clean_ir, clean_ir], dim=1)
        elif clean_ir.shape[1] == 6:
            paired = clean_ir
        else:
            raise ValueError(f"expected 3 or 6 channels, got {clean_ir.shape[1]}")
        return super().__call__(paired)


TEACHER_KINDS = {
    "clean_ir": StockTeacher,
    "degraded": StockTeacher,
    "fused": FusedTeacher,
    "dual_ir": DualIRTeacher,
}


def build_teacher(kind: str, ckpt: str | Path, device="cpu", **kw) -> BaseTeacher:
    if kind not in TEACHER_KINDS:
        raise ValueError(f"unknown teacher kind {kind!r}; {sorted(TEACHER_KINDS)}")
    t = TEACHER_KINDS[kind](ckpt, device=device, **kw)
    t.kind = kind
    return t


def decode_head(model, head: dict, conf: float = 0.001, iou: float = 0.6,
                max_det: int = 100):
    """Decode a raw training head dict with the stock decoder + NMS."""
    from ultralytics.utils.nms import non_max_suppression

    det = model.model[-1]
    if getattr(det, "end2end", False):
        raise TeacherError("end2end heads are not supported as teachers")
    with torch.no_grad():
        y = det._inference(head)  # [B, 4+nc, A]
        return non_max_suppression(y, conf, iou, max_det=max_det, nc=det.nc)
