"""privkd.losses — BoxKDX (DFL teacher -> YOLO26 student) + fused soft-label KD."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dirkd.losses import KDLosses, split_head


class BoxKDX(nn.Module):
    """L1 box KD when the teacher and student reg_max differ (YOLO12 -> YOLO26)."""

    def __init__(self, t_reg_max: int = 16, s_reg_max: int = 1, q_min: float = 0.3):
        super().__init__()
        self.t_reg_max = int(t_reg_max)
        self.s_reg_max = int(s_reg_max)
        self.q_min = float(q_min)

    def forward(self, s_boxes, t_boxes, s_scores, t_scores, s_feats, rho=None):
        if isinstance(s_boxes, (list, tuple)):  # per-level lists from split_head
            vals = [self.forward(sb, tb, ss, ts, sf, rho=rho)
                    for sb, tb, ss, ts, sf in zip(s_boxes, t_boxes, s_scores, t_scores, s_feats)]
            return torch.stack(vals).mean() if vals else torch.zeros((), device=s_feats[0].device)
        # s_boxes: (B, A, 4*s_reg_max) ; t_boxes: (B, A, 4*t_reg_max) grid units
        if self.t_reg_max > 1 and self.s_reg_max == 1:
            ar = torch.arange(self.t_reg_max, device=t_boxes.device,
                              dtype=t_boxes.dtype)
            tb = t_boxes.view(t_boxes.shape[0], t_boxes.shape[1], 4, self.t_reg_max)
            t_ltrb = (tb.softmax(-1) * ar).sum(-1)
        else:
            t_ltrb = t_boxes if t_boxes.shape[-1] == 4 else t_boxes[..., :4]
        s_ltrb = s_boxes if s_boxes.shape[-1] == 4 else s_boxes[..., :4]
        q = t_scores.sigmoid().max(-1).values if t_scores.dim() == 3 else t_scores
        mask = q > self.q_min
        if not mask.any():
            return torch.zeros((), device=s_boxes.device)
        d = (s_ltrb - t_ltrb).abs().sum(-1)
        w = q.clamp_min(0)
        return (d * w * mask).sum() / w.mul(mask).sum().clamp_min(1e-6)


class FusedKD(nn.Module):
    """Score + box soft-label KD from a fused teacher (no RGB feature KD)."""

    def __init__(self, reg_max: int = 16, lambda_score: float = 0.5,
                 lambda_box: float = 0.5, box_box=None):
        super().__init__()
        self.lambda_score = float(lambda_score)
        self.lambda_box = float(lambda_box)
        self.box = box_box or BoxKDX(16, reg_max)
        from dirkd.losses import BoxKD, ScoreKD
        self.score = ScoreKD()
        if box_box is None and int(reg_max) > 1:
            self.box = BoxKD(int(reg_max))

    def forward(self, s_head, t_head, s_feats, t_feats, fg, rho=None):
        s_boxes, s_scores = split_head(s_head, s_feats)
        t_boxes, t_scores = split_head(t_head, t_feats)
        terms = {}
        total = torch.zeros((), device=s_scores[0].device)
        terms["kd_fscore"] = self.score(s_scores, t_scores, fg, rho=rho)
        total = total + self.lambda_score * terms["kd_fscore"]
        terms["kd_fbox"] = self.box(s_boxes, t_boxes, s_scores, t_scores,
                                    s_feats, rho=rho)
        total = total + self.lambda_box * terms["kd_fbox"]
        return total, {k: v.detach() for k, v in terms.items()}
