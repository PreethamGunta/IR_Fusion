"""Knowledge-distillation losses with the exp10 loss-scale bug fixed.

The bug
-------
In experiment 10 the scalar KD term was broadcast onto the stock 3-vector
``[box, cls, dfl]`` (all already multiplied by the batch size).  The effective
KD weight was therefore ``~3/16`` of the intended one.  Here the total is

    total = det_loss.sum() + bs * ramp(epoch) * (lf*L_feat + ls*L_score + lb*L_box)

so every KD term is a per-sample mean and ``d total / dK = bs`` at ``ramp=1``.
``det`` is logged as ``det_loss.sum()/bs`` and ``kd_over_det`` as
``(lf*L_feat + ...)/det`` (the dimensionless KD share of the detection loss).

Terms
-----
``L_feat``   mean over active levels of ``sum_x w(x) cos_huber_loc(P_l(S_l), T_l)
             / sum_x w(x)``, ``w = M_fg + 0.25*(1-M_fg)`` (times ``rho_D`` in
             the Bayes-projected arm).
``L_score``  per-anchor, per-class BCE(sigmoid(s), sigmoid(t)) on teacher
             anchors with ``q = max_c sigmoid(t) > 0.05``, weighted by ``q``.
``L_box``    YOLO12: KL between DFL softmaxes (tau=1) on ``q > 0.3`` weighted
             by ``q``.  YOLO26 (reg_max=1): L1 on ltrb/stride.
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=1, eps=eps)


def cos_huber(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Scalar channel-normalised cosine + SmoothL1 (the exp10 reference)."""
    p, t = _norm(pred), _norm(target)
    cos = 1.0 - (p * t).sum(dim=1, keepdim=True)
    huber = F.smooth_l1_loss(p, t, reduction="none").mean(dim=1, keepdim=True)
    return 0.5 * cos.mean() + 0.5 * huber.mean()


def cos_huber_loc(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-location ``0.5*(1-cos) + 0.5*SmoothL1`` on channel-normalised maps."""
    p, t = _norm(pred), _norm(target)
    cos = 1.0 - (p * t).sum(dim=1, keepdim=True)
    huber = F.smooth_l1_loss(p, t, reduction="none").mean(dim=1, keepdim=True)
    return 0.5 * cos + 0.5 * huber


# ---------------------------------------------------------------------------
# level helpers
# ---------------------------------------------------------------------------

def level_sizes(feats: Iterable[torch.Tensor]) -> list[int]:
    return [int(f.shape[-2]) * int(f.shape[-1]) for f in feats]


def fg_masks(batch: dict, feats: list[torch.Tensor]) -> list[torch.Tensor]:
    """Rasterise GT boxes at the P3/P4/P5 feature resolutions.

    ``batch["bboxes"]`` are normalised xywh and ``batch["batch_idx"]`` the image
    index, exactly as Ultralytics' detector loss receives them.
    """
    img = batch["img"]
    dev = feats[0].device
    b, _, h, w = img.shape
    mask = torch.zeros(b, 1, h, w, device=dev, dtype=torch.float32)
    boxes = batch.get("bboxes")
    idx = batch.get("batch_idx")
    if boxes is not None and idx is not None and len(boxes):
        for bi, box in zip(idx.tolist(), boxes.tolist()):
            bi = int(bi)
            x, y, bw, bh = box
            x1 = int(max(0, min(w - 1, round((x - bw / 2) * w))))
            y1 = int(max(0, min(h - 1, round((y - bh / 2) * h))))
            x2 = int(max(0, min(w, round((x + bw / 2) * w))))
            y2 = int(max(0, min(h, round((y + bh / 2) * h))))
            if x2 > x1 and y2 > y1:
                mask[bi, 0, y1:y2, x1:x2] = 1.0
    return [F.interpolate(mask, size=tuple(f.shape[-2:]), mode="nearest")
            for f in feats]


def _flat_weight(mask: torch.Tensor | None, n: int, like: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones(n, device=like.device, dtype=like.dtype)
    return mask.reshape(n)


def split_head(head: dict, feats: list[torch.Tensor]) -> tuple[list, list]:
    """Split the flat head dict into per-level ``boxes`` / ``scores``."""
    sizes = level_sizes(feats)
    boxes, scores = [], []
    s = 0
    for n in sizes:
        boxes.append(head["boxes"][:, :, s:s + n])
        scores.append(head["scores"][:, :, s:s + n])
        s += n
    if s != head["boxes"].shape[-1]:
        raise ValueError(f"head has {head['boxes'].shape[-1]} anchors, "
                         f"features imply {s}")
    return boxes, scores


# ---------------------------------------------------------------------------
# terms
# ---------------------------------------------------------------------------

class FeatureKD(nn.Module):
    """1x1 projectors + foreground-weighted per-location feature alignment."""

    def __init__(self, student_ch: list[int], teacher_ch: list[int],
                 levels: Iterable[int] = (0, 1, 2)) -> None:
        super().__init__()
        if len(student_ch) != 3 or len(teacher_ch) != 3:
            raise ValueError(f"expected 3 levels, got {student_ch} vs {teacher_ch}")
        self.levels = tuple(int(i) for i in levels)
        self.proj = nn.ModuleList([
            nn.Conv2d(int(s), int(t), 1, bias=True)
            if k in self.levels else nn.Identity()
            for k, (s, t) in enumerate(zip(student_ch, teacher_ch))
        ])
        for k in self.levels:
            m = self.proj[k]
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="linear")
            nn.init.zeros_(m.bias)

    def forward(self, s_feats, t_feats, fg, rho=None,
                fg_only: bool = False) -> torch.Tensor:
        losses = []
        for k in self.levels:
            p = self.proj[k](s_feats[k].float())
            t = t_feats[k].float()
            loc = cos_huber_loc(p, t)
            w = fg[k].to(loc.dtype)
            if not fg_only:
                w = w + 0.25 * (1.0 - w)
            if rho is not None:
                w = w * rho[k].to(loc.dtype)
            losses.append((w * loc).sum() / (w.sum() + 1e-6))
        return torch.stack(losses).mean()


class ScoreKD(nn.Module):
    """Per-anchor, per-class BCE on the teacher's confident anchors."""

    q_min = 0.05

    def forward(self, s_scores, t_scores, fg, rho=None) -> torch.Tensor:
        losses = []
        for k, (s, t) in enumerate(zip(s_scores, t_scores)):
            s = s.float()
            t = t.float().sigmoid()
            q = t.max(dim=1).values                     # [B,A]
            keep = (q > self.q_min).to(q.dtype)
            bce = F.binary_cross_entropy_with_logits(
                s, t, reduction="none").mean(dim=1)     # [B,A]
            weight = q * keep
            if rho is not None:
                weight = weight * rho[k].reshape(weight.shape).to(weight.dtype)
            denom = weight.sum()
            if float(denom.detach()) <= 0:
                continue
            losses.append((bce * weight).sum() / denom)
        if not losses:
            return torch.zeros((), device=s_scores[0].device)
        return torch.stack(losses).mean()


class BoxKD(nn.Module):
    """DFL-KL (YOLO12) or ltrb-L1 (YOLO26) on teacher-confident anchors."""

    q_min = 0.3

    def __init__(self, reg_max: int = 16) -> None:
        super().__init__()
        self.reg_max = int(reg_max)

    def forward(self, s_boxes, t_boxes, s_scores, t_scores, feats, rho=None):
        losses = []
        for k, (sb, tb) in enumerate(zip(s_boxes, t_boxes)):
            sb, tb = sb.float(), tb.float()
            q = t_scores[k].float().sigmoid().max(dim=1).values
            keep = (q > self.q_min).to(q.dtype)
            weight = q * keep
            if rho is not None:
                weight = weight * rho[k].reshape(weight.shape).to(weight.dtype)
            denom = weight.sum()
            if float(denom.detach()) <= 0:
                continue
            if self.reg_max > 1:
                b, _, a = sb.shape
                s_log = F.log_softmax(
                    sb.view(b, 4, self.reg_max, a), dim=2)
                t_p = F.softmax(tb.view(b, 4, self.reg_max, a), dim=2)
                kl = F.kl_div(s_log, t_p, reduction="none").sum(dim=2)  # [B,4,A]
                per_anchor = kl.sum(dim=1)                              # [B,A]
            else:
                per_anchor = (sb - tb).abs().mean(dim=1)                # [B,A]
            losses.append((per_anchor * weight).sum() / denom)
        if not losses:
            return torch.zeros((), device=s_boxes[0].device)
        return torch.stack(losses).mean()


class DecomposedKDScaled(nn.Module):
    """Repaired exp10 full-Delta loss: preserve ``T_ir`` + learn ``Delta``.

    Both terms use the per-location foreground weighting and the scale fix; the
    compensation term is weighted by ``1 + alpha * ||Delta|| / mean||Delta||``.
    """

    def __init__(self, student_ch: list[int], teacher_ch: list[int],
                 alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.proj_p = nn.ModuleList([
            nn.Conv2d(int(s), int(t), 1) for s, t in zip(student_ch, teacher_ch)])
        self.proj_c = nn.ModuleList([
            nn.Conv2d(int(s), int(t), 1) for s, t in zip(student_ch, teacher_ch)])
        for m in list(self.proj_p) + list(self.proj_c):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="linear")
            nn.init.zeros_(m.bias)

    def forward(self, s_feats, t_ir, t_delta, fg) -> dict[str, torch.Tensor]:
        pres, comp = [], []
        for k, (fp, fc, s) in enumerate(zip(self.proj_p, self.proj_c, s_feats)):
            p = fp(s.float())
            loc = cos_huber_loc(p, t_ir[k].float())
            w = fg[k].to(loc.dtype)
            w = w + 0.25 * (1.0 - w)
            pres.append((w * loc).sum() / (w.sum() + 1e-6))

            d = t_delta[k].float()
            mag = d.pow(2).sum(dim=1, keepdim=True).sqrt()
            wd = 1.0 + self.alpha * mag / (mag.mean(dim=(2, 3), keepdim=True) + 1e-6)
            wd = wd * w
            loc_d = cos_huber_loc(fc(s.float()), d)
            comp.append((wd * loc_d).sum() / (wd.sum() + 1e-6))
        return {"kd_pres": torch.stack(pres).mean(),
                "kd_comp": torch.stack(comp).mean()}


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------

class KDLosses(nn.Module):
    """Feature + score + box KD for arms b/c/cp/f*/A2* (per-sample means)."""

    def __init__(self, student_ch: list[int], teacher_ch: list[int], *,
                 lambda_feat: float = 1.0, lambda_score: float = 0.5,
                 lambda_box: float = 0.5, reg_max: int = 16,
                 levels: Iterable[int] = (0, 1, 2),
                 feat_levels: Iterable[int] | None = None,
                 use_feat: bool = True, use_score: bool = True,
                 use_box: bool = True) -> None:
        super().__init__()
        self.lambda_feat = float(lambda_feat)
        self.lambda_score = float(lambda_score)
        self.lambda_box = float(lambda_box)
        self.use_feat = bool(use_feat)
        self.use_score = bool(use_score)
        self.use_box = bool(use_box)
        self.feat = (FeatureKD(student_ch, teacher_ch,
                               levels=feat_levels if feat_levels is not None else levels)
                     if self.use_feat else None)
        self.score = ScoreKD() if self.use_score else None
        self.box = BoxKD(reg_max) if self.use_box else None

    def forward(self, s_feats, t_feats, s_head, t_head, fg,
                rho=None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        s_boxes, s_scores = split_head(s_head, s_feats)
        t_boxes, t_scores = split_head(t_head, t_feats)
        terms: dict[str, torch.Tensor] = {}
        total = torch.zeros((), device=s_feats[0].device, dtype=torch.float32)
        if self.feat is not None:
            terms["kd_feat"] = self.feat(s_feats, t_feats, fg, rho=rho)
            total = total + self.lambda_feat * terms["kd_feat"]
        if self.score is not None:
            terms["kd_score"] = self.score(s_scores, t_scores, fg, rho=rho)
            total = total + self.lambda_score * terms["kd_score"]
        if self.box is not None:
            terms["kd_box"] = self.box(s_boxes, t_boxes, s_scores, t_scores,
                                       s_feats, rho=rho)
            total = total + self.lambda_box * terms["kd_box"]
        return total, {k: v.detach() for k, v in terms.items()}


def combine_losses(det_loss: torch.Tensor, kd_total: torch.Tensor,
                   batch_size: int, warm: float = 1.0,
                   lambda_scale: float = 1.0) -> torch.Tensor:
    """``total = det.sum() + bs * ramp * lambda_scale * KD`` (the scale fix).

    ``KDLosses`` returns a per-sample mean, so multiplying by ``bs`` puts it on
    the same footing as the stock detection loss (which is a sum over the
    batch).  With ``warm=1, lambda_scale=1`` the derivative w.r.t. the KD value
    is exactly ``bs``.
    """
    det = det_loss.sum() if det_loss.dim() else det_loss
    return det + float(batch_size) * float(warm) * float(lambda_scale) * kd_total


def build_kd(student_ch: list[int], teacher_ch: list[int], **kw) -> KDLosses:
    return KDLosses(student_ch, teacher_ch, **kw)


__all__ = [
    "cos_huber", "cos_huber_loc", "fg_masks", "split_head", "level_sizes",
    "FeatureKD", "ScoreKD", "BoxKD", "DecomposedKDScaled", "KDLosses",
    "build_kd",
]
