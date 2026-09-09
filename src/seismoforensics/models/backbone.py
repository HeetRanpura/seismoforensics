"""
1D CNN backbone for seismoforensics multi-task model.

Operates on fixed-length waveform windows (time series) and optionally fuses
physics-based discriminant features via late fusion before the task heads.

Architecture:
    Input: [batch, in_channels, time_steps]
        + optional physics features: [batch, n_physics_features]
    → Stacked Conv1d blocks (Conv → BatchNorm → ReLU → MaxPool)
    → Global Average Pooling → Linear projection to embedding_dim
    → (if use_physics_features) Concatenate physics features
    → Linear fusion → dropout → embedding

The embedding is then passed to :class:`~seismoforensics.models.heads.ClassificationHead`
and :class:`~seismoforensics.models.heads.RegressionHead`.

All architecture hyperparameters are driven by ``configs/model.yaml``.

Usage::

    import torch, yaml
    from seismoforensics.models.backbone import SeismoCNNBackbone

    with open("configs/model.yaml") as f:
        cfg = yaml.safe_load(f)

    model = SeismoCNNBackbone(cfg["backbone"])
    x = torch.randn(8, 1, 3000)   # batch=8, 1 channel, 60s @ 50sps
    feats = torch.randn(8, 10)    # physics features
    embedding = model(x, physics_features=feats)  # → [8, 256]
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """A single Conv1d → BatchNorm1d → ReLU → MaxPool1d block.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Convolution kernel size.
        pool_size: MaxPool kernel / stride.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        pool_size: int,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2  # "same" padding for odd kernels
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=pool_size, stride=pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.pool(self.relu(self.bn(self.conv(x))))


class SeismoCNNBackbone(nn.Module):
    """1D CNN backbone for seismic waveform representation learning.

    Args:
        config: Dictionary from ``configs/model.yaml`` → ``backbone`` section.

    Input shapes:
        ``x``: ``[batch, in_channels, time_steps]``
        ``physics_features``: ``[batch, n_physics_features]`` (optional)

    Output shape:
        ``[batch, embedding_dim]`` — shared embedding for both task heads.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = config

        in_channels: int = config.get("in_channels", 1)
        conv_blocks_cfg: list[list[int]] = config.get(
            "conv_blocks", [[32, 7, 2], [64, 5, 2], [128, 3, 2], [256, 3, 2]]
        )
        self.embedding_dim: int = config.get("embedding_dim", 256)
        self.use_physics: bool = config.get("use_physics_features", True)
        self.n_physics: int = config.get("n_physics_features", 10)
        dropout_p: float = config.get("dropout", 0.3)

        # CNN blocks
        blocks: list[nn.Module] = []
        current_channels = in_channels
        for out_ch, kernel, pool in conv_blocks_cfg:
            blocks.append(ConvBlock(current_channels, out_ch, kernel, pool))
            current_channels = out_ch
        self.conv_blocks = nn.Sequential(*blocks)

        # Global average pooling + projection
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(current_channels, self.embedding_dim)

        # Late fusion with physics features
        if self.use_physics:
            fused_dim = self.embedding_dim + self.n_physics
            self.fusion = nn.Sequential(
                nn.Linear(fused_dim, self.embedding_dim),
                nn.ReLU(inplace=True),
            )

        self.dropout = nn.Dropout(p=dropout_p)
        self._init_weights()

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        physics_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Waveform tensor ``[batch, in_channels, time_steps]``.
            physics_features: Optional physics feature tensor
                ``[batch, n_physics_features]``.  If ``use_physics_features``
                is True in config but this is ``None``, a zero tensor is used.

        Returns:
            Shared embedding tensor ``[batch, embedding_dim]``.
        """
        # CNN path
        h = self.conv_blocks(x)           # [B, C, T']
        h = self.gap(h).squeeze(-1)       # [B, C]
        h = self.proj(h)                  # [B, embedding_dim]

        # Late fusion with physics features
        if self.use_physics:
            if physics_features is None:
                physics_features = torch.zeros(
                    h.shape[0], self.n_physics, device=h.device, dtype=h.dtype
                )
            h = torch.cat([h, physics_features], dim=1)  # [B, embedding_dim + n_physics]
            h = self.fusion(h)                           # [B, embedding_dim]

        h = self.dropout(h)
        return h

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """Kaiming normal init for Conv layers; Xavier for Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
