# -*- coding: utf-8 -*-
"""Focal loss used in UMNet training.

Extracted verbatim (as a standalone module) from the project's
``utils/loss.py``.  The ``mean`` reduction averages over valid
(non-ignored) pixels only, so ignored background pixels do not dilute
the loss when labels are sparse.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=None, ignore_index=-100, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Cross-entropy on raw logits (no softmax applied to inputs).
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            reduction='none',
            ignore_index=self.ignore_index
        )

        # pt = probability of the reference class.
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            # Only valid when alpha is a tensor indexed by class index
            # (targets at ignored positions must not be used).
            alpha = self.alpha[targets]
            focal_loss = alpha * focal_loss

        if self.reduction == 'mean':
            if self.ignore_index is not None:
                valid = (targets != self.ignore_index)
                return focal_loss.sum() / valid.sum().clamp(min=1).to(focal_loss.dtype)
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
