"""Tests for seismoforensics model architecture."""

from __future__ import annotations

import torch
import pytest

from seismoforensics.models.backbone import SeismoCNNBackbone, ConvBlock
from seismoforensics.models.heads import ClassificationHead, RegressionHead
from seismoforensics.models.multitask_model import SeismoForensicsModel


def _backbone_cfg() -> dict:
    return {
        "in_channels": 1,
        "conv_blocks": [[32, 7, 2], [64, 5, 2], [128, 3, 2]],
        "embedding_dim": 128,
        "use_physics_features": True,
        "n_physics_features": 10,
        "dropout": 0.0,  # disable for deterministic tests
    }


def _model_cfg() -> dict:
    return {
        "backbone": _backbone_cfg(),
        "classification_head": {"n_classes": 1, "hidden_dim": 64},
        "regression_head": {"hidden_dim": 64},
        "loss": {},
    }


class TestConvBlock:
    def test_output_shape(self):
        block = ConvBlock(in_channels=1, out_channels=32, kernel_size=7, pool_size=2)
        x = torch.randn(4, 1, 200)
        out = block(x)
        assert out.shape[0] == 4
        assert out.shape[1] == 32
        assert out.shape[2] == 100  # pooled by 2


class TestSeismoCNNBackbone:
    def test_output_shape_with_physics(self):
        backbone = SeismoCNNBackbone(_backbone_cfg())
        x = torch.randn(8, 1, 3000)
        physics = torch.randn(8, 10)
        emb = backbone(x, physics_features=physics)
        assert emb.shape == (8, 128)

    def test_output_shape_without_physics(self):
        cfg = _backbone_cfg()
        cfg["use_physics_features"] = False
        backbone = SeismoCNNBackbone(cfg)
        x = torch.randn(8, 1, 3000)
        emb = backbone(x)
        assert emb.shape == (8, 128)

    def test_physics_none_uses_zeros(self):
        backbone = SeismoCNNBackbone(_backbone_cfg())
        x = torch.randn(4, 1, 3000)
        emb_none = backbone(x, physics_features=None)
        zeros = torch.zeros(4, 10)
        emb_zeros = backbone(x, physics_features=zeros)
        # Both should produce same result (zeros is the default)
        assert torch.allclose(emb_none, emb_zeros, atol=1e-5)

    def test_no_nan_in_output(self):
        backbone = SeismoCNNBackbone(_backbone_cfg())
        x = torch.randn(4, 1, 3000)
        emb = backbone(x)
        assert not torch.isnan(emb).any()


class TestHeads:
    def test_classification_head_shape(self):
        head = ClassificationHead(128, {"n_classes": 1, "hidden_dim": 64})
        emb = torch.randn(8, 128)
        out = head(emb)
        assert out.shape == (8, 1)

    def test_regression_head_shape(self):
        head = RegressionHead(128, {"hidden_dim": 64})
        emb = torch.randn(8, 128)
        out = head(emb)
        assert out.shape == (8, 1)


class TestMultiTaskModel:
    def test_forward_output_shapes(self):
        model = SeismoForensicsModel(_model_cfg())
        x = torch.randn(8, 1, 3000)
        physics = torch.randn(8, 10)
        cls_logits, mag_pred, embedding = model(x, physics_features=physics)
        assert cls_logits.shape == (8, 1)
        assert mag_pred.shape == (8, 1)
        assert embedding.shape == (8, 128)

    def test_backward_no_nan_gradients(self):
        model = SeismoForensicsModel(_model_cfg())
        x = torch.randn(4, 1, 3000)
        physics = torch.randn(4, 10)
        cls_logits, mag_pred, _ = model(x, physics_features=physics)
        loss = cls_logits.mean() + mag_pred.mean()
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"

    def test_predict_proba_in_zero_one(self):
        model = SeismoForensicsModel(_model_cfg())
        x = torch.randn(4, 1, 3000)
        probs, mag = model.predict_proba(x)
        assert probs.shape == (4, 1)
        assert (probs >= 0.0).all() and (probs <= 1.0).all()
