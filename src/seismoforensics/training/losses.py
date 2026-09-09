"""
Joint loss functions for seismoforensics multi-task training.

Implements:
- Focal loss for the binary classification head (earthquake vs. explosion).
  Focal loss down-weights easy examples and focuses training on hard ones,
  which is effective for the extreme class imbalance in this task.
- Huber (smooth L1) loss for the magnitude regression head.
- Joint loss = λ_cls * L_cls + λ_reg * L_reg, with both λ values config-driven.

All loss weights are read from ``configs/model.yaml`` → ``loss`` — they are
NOT hardcoded.  This is intentional: loss weighting is a key hyperparameter
that interacts with the class imbalance ratio and must be tracked in MLflow.

References:
- Lin et al. (2017): Focal Loss for Dense Object Detection (RetinaNet).
  https://arxiv.org/abs/1708.02002

Usage::

    import torch, yaml
    from seismoforensics.training.losses import JointLoss

    with open("configs/model.yaml") as f:
        cfg = yaml.safe_load(f)

    criterion = JointLoss(cfg["loss"])
    cls_logits = torch.randn(8, 1)
    mag_pred   = torch.randn(8, 1)
    labels     = torch.randint(0, 2, (8, 1)).float()  # 0=earthquake, 1=explosion
    magnitudes = torch.randn(8, 1)

    loss, breakdown = criterion(cls_logits, mag_pred, labels, magnitudes)
    # breakdown: {"cls": float, "reg": float, "total": float}
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss for imbalanced classification.

    Args:
        gamma: Focusing parameter (0 = standard BCE).  Higher = more focus
               on hard, misclassified examples.
        alpha: Class weight for the positive (explosion) class.
               Typically set > 0.5 to upweight the minority class.
        reduction: "mean" | "sum" | "none".
    """

    def __init__(
        self, gamma: float = 2.0, alpha: float = 0.75, reduction: str = "mean"
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: Raw model logits ``[batch, 1]`` or ``[batch]``.
            targets: Binary labels ``[batch, 1]`` or ``[batch]`` (float).

        Returns:
            Scalar loss (if reduction="mean").
        """
        logits = logits.view(-1)
        targets = targets.view(-1)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)  # probability of the true class

        # Alpha weighting: alpha for positives, (1-alpha) for negatives
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * (1.0 - pt) ** self.gamma
        loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class JointLoss(nn.Module):
    """Joint multi-task loss: focal (classification) + Huber (regression).

    Args:
        config: Dictionary from ``configs/model.yaml`` → ``loss`` section.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.lambda_cls: float = config.get("lambda_cls", 1.0)
        self.lambda_reg: float = config.get("lambda_reg", 0.5)

        self.focal = FocalLoss(
            gamma=config.get("focal_gamma", 2.0),
            alpha=config.get("focal_alpha", 0.75),
        )
        self.huber = nn.HuberLoss(
            delta=config.get("huber_delta", 0.5), reduction="mean"
        )

    def forward(
        self,
        cls_logits: torch.Tensor,
        mag_pred: torch.Tensor,
        cls_targets: torch.Tensor,
        mag_targets: torch.Tensor,
        mag_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute the joint loss.

        Args:
            cls_logits: ``[batch, 1]`` raw classification logits.
            mag_pred: ``[batch, 1]`` magnitude predictions.
            cls_targets: ``[batch, 1]`` binary labels (0=EQ, 1=explosion, float).
            mag_targets: ``[batch, 1]`` ground-truth magnitudes.
            mag_mask: Optional boolean mask ``[batch]``; True where magnitude
                target is valid.  Masked samples are excluded from Huber loss.
                This handles events where magnitude is NaN (missing).

        Returns:
            Tuple ``(total_loss, breakdown_dict)`` where ``breakdown_dict``
            contains ``"cls"``, ``"reg"``, ``"total"`` as Python floats for
            logging to MLflow.
        """
        l_cls = self.focal(cls_logits, cls_targets.float())

        # Regression loss — apply only to valid (non-NaN) magnitudes
        if mag_mask is not None:
            valid = mag_mask.view(-1)
        else:
            valid = ~torch.isnan(mag_targets.view(-1))

        if valid.any():
            l_reg = self.huber(
                mag_pred.view(-1)[valid],
                mag_targets.view(-1)[valid],
            )
        else:
            l_reg = torch.tensor(0.0, device=cls_logits.device)

        total = self.lambda_cls * l_cls + self.lambda_reg * l_reg

        breakdown = {
            "cls": float(l_cls.item()),
            "reg": float(l_reg.item()),
            "total": float(total.item()),
        }
        return total, breakdown
