"""
Multi-task seismoforensics model.

Composes the shared backbone with the classification and regression heads
into a single module.  Forward pass returns all three outputs so that:
- The joint loss can be computed externally (``training/losses.py``).
- The raw embedding is accessible for interpretability / probing.

Usage::

    import torch, yaml
    from seismoforensics.models.multitask_model import SeismoForensicsModel

    with open("configs/model.yaml") as f:
        cfg = yaml.safe_load(f)

    model = SeismoForensicsModel(cfg)
    x = torch.randn(8, 1, 3000)
    physics = torch.randn(8, 10)
    cls_logits, mag_pred, embedding = model(x, physics_features=physics)
    # cls_logits: [8, 1]  raw logit — apply sigmoid for probability
    # mag_pred:   [8, 1]  magnitude estimate
    # embedding:  [8, 256] shared representation
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from seismoforensics.models.backbone import SeismoCNNBackbone
from seismoforensics.models.heads import ClassificationHead, RegressionHead


class SeismoForensicsModel(nn.Module):
    """Multi-task seismic event classification + magnitude regression model.

    Args:
        config: Full ``configs/model.yaml`` dictionary.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        backbone_cfg = config["backbone"]
        cls_cfg = config["classification_head"]
        reg_cfg = config["regression_head"]

        self.backbone = SeismoCNNBackbone(backbone_cfg)
        embedding_dim: int = backbone_cfg.get("embedding_dim", 256)

        self.cls_head = ClassificationHead(embedding_dim, cls_cfg)
        self.reg_head = RegressionHead(embedding_dim, reg_cfg)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        physics_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Waveform tensor ``[batch, in_channels, time_steps]``.
            physics_features: Optional ``[batch, n_physics_features]``.

        Returns:
            Tuple ``(cls_logits, mag_pred, embedding)``:
            - ``cls_logits``: ``[batch, n_classes]`` — raw classification logits.
            - ``mag_pred``:   ``[batch, 1]``          — magnitude prediction.
            - ``embedding``:  ``[batch, embedding_dim]`` — shared representation.
        """
        embedding = self.backbone(x, physics_features=physics_features)
        cls_logits = self.cls_head(embedding)
        mag_pred = self.reg_head(embedding)
        return cls_logits, mag_pred, embedding

    # ------------------------------------------------------------------
    def predict_proba(
        self,
        x: torch.Tensor,
        physics_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convenience wrapper returning calibrated probability + magnitude.

        Args:
            x: Waveform tensor.
            physics_features: Optional physics features.

        Returns:
            ``(explosion_probability, magnitude_estimate)`` — both ``[batch, 1]``.
        """
        self.eval()
        with torch.no_grad():
            cls_logits, mag_pred, _ = self.forward(x, physics_features)
        prob = torch.sigmoid(cls_logits)
        return prob, mag_pred
