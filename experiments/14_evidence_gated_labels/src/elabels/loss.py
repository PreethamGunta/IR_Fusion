"""Weighted detection loss: honour per-GT evidence levels.

``WeightedDetectionLoss(v8DetectionLoss)`` keeps the stock loss exactly at level
0 and adds three things:

* a 6th target column ``level`` (``batch["level"]``), padded by ``preprocess6``;
* foreground targets scaled by ``LEVEL_WEIGHTS[level]`` (soft levels down-weight
  cls and box; level 6 = ignore);
* background anchors inside an ignored GT box are excluded (``ign_bg``).

The YOLO12 head only; end-to-end heads raise ``NotImplementedError``.
"""
from __future__ import annotations

import torch

from ultralytics.utils.loss import BboxLoss, TaskAlignedAssigner, v8DetectionLoss
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.tal import make_anchors

from .gate import LEVEL_WEIGHTS

_LEVEL_W = torch.tensor(LEVEL_WEIGHTS, dtype=torch.float32)


class WeightedDetectionLoss(v8DetectionLoss):
    """``v8DetectionLoss`` with per-GT evidence weights."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        m = model.model[-1]
        if getattr(m, "end2end", False) or int(getattr(m, "reg_max", 16)) == 1:
            raise NotImplementedError(
                "WeightedDetectionLoss supports YOLO12 (non-end-to-end) heads only")
        self.level_weights = _LEVEL_W.to(self.device)

    def preprocess6(self, targets: torch.Tensor, batch_size: int,
                    scale_tensor: torch.Tensor) -> torch.Tensor:
        """``preprocess`` with a level column: (b, m, 6) [cls,xyxy,level]."""
        nl, ne = targets.shape  # ne == 7
        if nl == 0:
            return torch.zeros(batch_size, 0, ne - 1, device=self.device)
        batch_idx = targets[:, 0].long()
        _, counts = batch_idx.unique(return_counts=True)
        counts = counts.to(dtype=torch.int32)
        out = torch.zeros(batch_size, int(counts.max()), ne - 1, device=self.device)
        offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=self.device)
        offsets.scatter_add_(0, batch_idx + 1, torch.ones_like(batch_idx))
        offsets = offsets.cumsum(0)
        within_idx = torch.arange(nl, device=self.device) - offsets[batch_idx]
        out[batch_idx, within_idx] = targets[:, 1:]
        out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def get_assigned_targets_and_loss(self, preds, batch):
        loss = torch.zeros(3, device=self.device)
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device,
                             dtype=dtype) * self.stride[0]

        level = batch.get("level")
        if level is None:
            level = torch.zeros_like(batch["cls"])
        targets = torch.cat((batch["batch_idx"].view(-1, 1),
                             batch["cls"].view(-1, 1).float(),
                             batch["bboxes"], level.view(-1, 1).float()), 1)
        targets = self.preprocess6(targets.to(self.device), batch_size,
                                   scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes, gt_level = targets.split((1, 4, 1), 2)
        gt_labels = gt_labels.long()
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        w_gt = self.level_weights[gt_level.long().squeeze(-1).clamp(0, 6)]  # (b,m)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt)

        idx = target_gt_idx.clamp(min=0)
        w_a = w_gt.gather(1, idx)  # (b, a)
        ign_a = fg_mask & (w_a == 0)

        # background anchors inside an ignored GT box -> don't-care
        ign_bg = torch.zeros_like(fg_mask)
        pts = anchor_points * stride_tensor  # (b?, a, 2)
        if pts.ndim == 2:
            pts = pts.unsqueeze(0)
        for bi in range(batch_size):
            for mi in range(gt_bboxes.shape[1]):
                if not bool(mask_gt[bi, mi, 0]) or float(w_gt[bi, mi]) != 0.0:
                    continue
                x1, y1, x2, y2 = gt_bboxes[bi, mi].tolist()
                p = pts[bi]
                inside = ((p[:, 0] >= x1) & (p[:, 0] <= x2)
                          & (p[:, 1] >= y1) & (p[:, 1] <= y2))
                ign_bg[bi] |= inside & (~fg_mask[bi])

        target_scores = target_scores * w_a[..., None]
        keep = ~(ign_a | ign_bg)
        target_scores_sum = max(target_scores[keep].sum(), 1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        bce_loss = bce_loss * keep[..., None].to(dtype)
        loss[1] = bce_loss.sum() / target_scores_sum

        box_mask = fg_mask & ~ign_a
        if box_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points,
                target_bboxes / stride_tensor, target_scores, target_scores_sum,
                box_mask, imgsz, stride_tensor)
        else:
            loss[0] += pred_distri[..., :0].sum()

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return ((fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
                loss, dict(zip(self.loss_names, loss.detach())))
