"""
Classification and regression task heads for seismoforensics.

Both heads accept the shared embedding from
:class:`~seismoforensics.models.backbone.SeismoCNNBackbone` and produce
independent predictions.

Classification head → earthquake vs. explosion (binary)
Regression head    → continuous magnitude estimate

Usage::

    import torch, yaml
    from seismoforensics.models.heads import ClassificationHead, RegressionHead

    with open("configs/model.yaml") as f:
        cfg = yaml.safe_load(f)

    cls_head = ClassificationHead(embedding_dim=256, config=cfg["classification_head"])
    reg_head = RegressionHead(embedding_dim=256, config=cfg["regression_head"])

    embedding = torch.randn(8, 256)
    logit = cls_head(embedding)   # → [8, 1]
    mag   = reg_head(embedding)   # → [8, 1]
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """Binary classification head: earthquake vs. explosion.

    A two-layer MLP ending in a single logit (apply sigmoid externally
    or use :class:`torch.nn.BCEWithLogitsLoss`).

    For multi-class subtype classification, set ``n_classes > 1``
    and switch to CrossEntropyLoss downstream.

    Args:
        embedding_dim: Dimension of the shared backbone embedding.
        config: Dictionary from ``configs/model.yaml``
            → ``classification_head``.

    Input:  ``[batch, embedding_dim]``
    Output: ``[batch, n_classes]``  (raw logits, no activation applied)
    """

    def __init__(self, embedding_dim: int, config: dict[str, Any]) -> None:
        super().__init__()
        n_classes: int = config.get("n_classes", 1)
        hidden_dim: int = config.get("hidden_dim", 128)

        self.head = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, n_classes),
        )
        self._init_weights()

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.head(embedding)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


class RegressionHead(nn.Module):
    """Magnitude regression head.

    A two-layer MLP with a linear output (no activation on the final layer —
    magnitude can be any positive float).

    Args:
        embedding_dim: Dimension of the shared backbone embedding.
        config: Dictionary from ``configs/model.yaml`` → ``regression_head``.

    Input:  ``[batch, embedding_dim]``
    Output: ``[batch, 1]``  (magnitude prediction)
    """

    def __init__(self, embedding_dim: int, config: dict[str, Any]) -> None:
        super().__init__()
        hidden_dim: int = config.get("hidden_dim", 128)

        self.head = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_dim, 1),
        )
        self._init_weights()

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.head(embedding)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
