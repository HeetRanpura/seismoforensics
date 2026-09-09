"""
Training loop for seismoforensics.

Trains the multi-task model (or the GBT baseline) using configuration
from ``configs/train.yaml`` and ``configs/model.yaml``.

Key design decisions:
- Global seed is set before any data loading or model construction.
- All hyperparameters come from YAML configs; nothing is hardcoded.
- Experiments are tracked with MLflow (metrics, config, best checkpoint).
- Early stopping monitors validation F1 on the explosion (minority) class.
- The GBT baseline on physics features is trained with ``--model=baseline``.

Usage::

    # Deep model (default)
    python scripts/train.py --data-config configs/data.yaml \\
                            --model-config configs/model.yaml \\
                            --train-config configs/train.yaml

    # Classical GBT baseline
    python scripts/train.py --model baseline \\
                            --train-config configs/train.yaml
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

from seismoforensics.models.multitask_model import SeismoForensicsModel
from seismoforensics.training.losses import JointLoss
from seismoforensics.utils.logging import get_logger
from seismoforensics.utils.seed import set_global_seed

log = get_logger(__name__)

# Physics discriminant feature columns (must match discriminants.py output)
PHYSICS_FEATURE_COLS = [
    "ps_amplitude_ratio", "spectral_ratio_hf_lf", "corner_frequency_hz",
    "spectral_centroid_hz", "coda_duration_s", "p_complexity",
    "snr_p_db", "snr_s_db", "s_p_peak_ratio", "ms_mb",
]


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------
def _resolve_device(device_cfg: str) -> torch.device:
    """Resolve device string from config.

    Supports "auto", "cpu", "cuda", "mps".
    """
    if device_cfg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_cfg)


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
def _build_tensors(
    df: pd.DataFrame,
    waveform_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert a split DataFrame into (waveform, physics, label, magnitude) tensors.

    Args:
        df: Split DataFrame with ``waveform`` (numpy array column or path),
            physics feature columns, ``class_label``, and ``magnitude``.
        waveform_length: Expected number of time steps per waveform.
        device: Target device.

    Returns:
        Tuple of tensors: (waveforms, physics_feats, labels, magnitudes).
    """
    # Waveforms — expected as numpy arrays stored in a column named "waveform"
    if "waveform" in df.columns:
        waveforms = np.stack(df["waveform"].values).astype(np.float32)
    else:
        # Placeholder: zero tensors (waveform loading handled upstream)
        waveforms = np.zeros((len(df), 1, waveform_length), dtype=np.float32)

    # Physics features (fill NaN with 0; NaN indicates unavailable feature)
    phys_cols = [c for c in PHYSICS_FEATURE_COLS if c in df.columns]
    physics = df[phys_cols].fillna(0.0).values.astype(np.float32)

    # Labels: 0 = earthquake, 1 = explosion
    labels = (df["class_label"] == "explosion").astype(np.float32).values

    # Magnitudes (may contain NaN)
    magnitudes = df["magnitude"].values.astype(np.float32)

    x = torch.tensor(waveforms, device=device)
    ph = torch.tensor(physics, device=device)
    y_cls = torch.tensor(labels, device=device).unsqueeze(1)
    y_reg = torch.tensor(magnitudes, device=device).unsqueeze(1)

    return x, ph, y_cls, y_reg


# ---------------------------------------------------------------------------
# Deep model training
# ---------------------------------------------------------------------------
def train_deep_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_config: dict[str, Any],
    train_config: dict[str, Any],
    run_name: str | None = None,
) -> SeismoForensicsModel:
    """Train the multi-task CNN model.

    Args:
        train_df: Training split DataFrame.
        val_df: Validation split DataFrame.
        model_config: Contents of ``configs/model.yaml``.
        train_config: Contents of ``configs/train.yaml``.
        run_name: Optional MLflow run name.

    Returns:
        Trained :class:`~seismoforensics.models.multitask_model.SeismoForensicsModel`.
    """
    seed = train_config.get("seed", 42)
    set_global_seed(seed)

    t_cfg = train_config.get("training", {})
    device = _resolve_device(t_cfg.get("device", "auto"))
    log.info("training_device", device=str(device))

    waveform_s = model_config["backbone"].get("window_s", 60.0)
    target_rate = train_config.get("preprocessing", {}).get("target_sample_rate", 50.0)
    waveform_length = int(waveform_s * target_rate)

    # Build tensors
    x_tr, ph_tr, y_cls_tr, y_reg_tr = _build_tensors(train_df, waveform_length, device)
    x_val, ph_val, y_cls_val, y_reg_val = _build_tensors(val_df, waveform_length, device)

    batch_size = t_cfg.get("batch_size", 64)
    train_loader = DataLoader(
        TensorDataset(x_tr, ph_tr, y_cls_tr, y_reg_tr),
        batch_size=batch_size, shuffle=True, drop_last=True,
    )

    # Model and optimiser
    model = SeismoForensicsModel(model_config).to(device)
    criterion = JointLoss(model_config.get("loss", {}))
    optimiser = AdamW(
        model.parameters(),
        lr=t_cfg.get("learning_rate", 1e-3),
        weight_decay=t_cfg.get("weight_decay", 1e-4),
    )
    n_epochs = t_cfg.get("num_epochs", 100)
    scheduler = CosineAnnealingLR(
        optimiser,
        T_max=n_epochs,
        eta_min=t_cfg.get("lr_min", 1e-6),
    )
    patience = t_cfg.get("early_stopping_patience", 15)
    grad_clip = t_cfg.get("grad_clip_norm", 1.0)
    model_dir = Path(t_cfg.get("model_dir", "models"))
    model_dir.mkdir(parents=True, exist_ok=True)

    # MLflow
    mlflow_cfg = train_config.get("mlflow", {})
    mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "mlruns"))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "seismoforensics"))

    best_val_f1 = -1.0
    epochs_no_improve = 0
    best_ckpt_path = model_dir / "best_model.pt"

    with mlflow.start_run(run_name=run_name) as run:
        # Log full configs as params
        mlflow.log_params(_flatten_dict(model_config, "model"))
        mlflow.log_params(_flatten_dict(train_config, "train"))

        for epoch in range(1, n_epochs + 1):
            # --- Training ---
            model.train()
            epoch_loss = {"cls": 0.0, "reg": 0.0, "total": 0.0}
            n_batches = 0

            for x_b, ph_b, y_cls_b, y_reg_b in train_loader:
                optimiser.zero_grad()
                cls_logits, mag_pred, _ = model(x_b, ph_b)
                loss, breakdown = criterion(cls_logits, mag_pred, y_cls_b, y_reg_b)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimiser.step()

                for k, v in breakdown.items():
                    epoch_loss[k] += v
                n_batches += 1

            scheduler.step()

            for k in epoch_loss:
                epoch_loss[k] /= max(n_batches, 1)

            # --- Validation ---
            model.eval()
            with torch.no_grad():
                cls_logits_val, mag_pred_val, _ = model(x_val, ph_val)
                val_loss, val_breakdown = criterion(
                    cls_logits_val, mag_pred_val, y_cls_val, y_reg_val
                )

            val_probs = torch.sigmoid(cls_logits_val).cpu().numpy().flatten()
            val_preds = (val_probs >= 0.5).astype(int)
            val_labels = y_cls_val.cpu().numpy().flatten().astype(int)

            val_f1_explosion = float(
                f1_score(val_labels, val_preds, pos_label=1, zero_division=0)
            )

            # Log to MLflow
            metrics = {
                "train/loss_total": epoch_loss["total"],
                "train/loss_cls": epoch_loss["cls"],
                "train/loss_reg": epoch_loss["reg"],
                "val/loss_total": val_breakdown["total"],
                "val/loss_cls": val_breakdown["cls"],
                "val/loss_reg": val_breakdown["reg"],
                "val/explosion_f1": val_f1_explosion,
            }
            mlflow.log_metrics(metrics, step=epoch)

            log.info(
                "epoch_complete",
                epoch=epoch,
                train_loss=round(epoch_loss["total"], 4),
                val_explosion_f1=round(val_f1_explosion, 4),
            )

            # Early stopping
            if val_f1_explosion > best_val_f1:
                best_val_f1 = val_f1_explosion
                epochs_no_improve = 0
                torch.save(model.state_dict(), best_ckpt_path)
                log.info("checkpoint_saved", epoch=epoch, val_f1=round(best_val_f1, 4))
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    log.info("early_stopping", epoch=epoch, patience=patience)
                    break

        mlflow.log_metric("best_val_explosion_f1", best_val_f1)
        if mlflow_cfg.get("log_model", True):
            mlflow.log_artifact(str(best_ckpt_path))

        log.info("training_complete", best_val_f1=round(best_val_f1, 4), run_id=run.info.run_id)

    # Load best weights before returning
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))
    return model


# ---------------------------------------------------------------------------
# GBT baseline training
# ---------------------------------------------------------------------------
def train_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_config: dict[str, Any],
    train_config: dict[str, Any],
) -> GradientBoostingClassifier:
    """Train the GBT baseline classifier on physics discriminant features only.

    Args:
        train_df: Training split DataFrame.
        val_df: Validation split DataFrame.
        model_config: Contents of ``configs/model.yaml``.
        train_config: Contents of ``configs/train.yaml``.

    Returns:
        Fitted :class:`~sklearn.ensemble.GradientBoostingClassifier`.
    """
    seed = train_config.get("seed", 42)
    set_global_seed(seed)

    baseline_cfg = model_config.get("baseline", {})
    phys_cols = [c for c in PHYSICS_FEATURE_COLS if c in train_df.columns]

    X_train = train_df[phys_cols].fillna(0.0).values
    y_train = (train_df["class_label"] == "explosion").astype(int).values
    X_val = val_df[phys_cols].fillna(0.0).values
    y_val = (val_df["class_label"] == "explosion").astype(int).values

    clf = GradientBoostingClassifier(
        n_estimators=baseline_cfg.get("n_estimators", 200),
        max_depth=baseline_cfg.get("max_depth", 5),
        learning_rate=baseline_cfg.get("learning_rate", 0.05),
        subsample=baseline_cfg.get("subsample", 0.8),
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    val_preds = clf.predict(X_val)
    val_f1 = float(f1_score(y_val, val_preds, pos_label=1, zero_division=0))
    log.info("baseline_training_complete", val_explosion_f1=round(val_f1, 4))

    mlflow_cfg = train_config.get("mlflow", {})
    mlflow.set_tracking_uri(mlflow_cfg.get("tracking_uri", "mlruns"))
    mlflow.set_experiment(mlflow_cfg.get("experiment_name", "seismoforensics"))
    with mlflow.start_run(run_name="gbt_baseline"):
        mlflow.log_params(_flatten_dict(baseline_cfg, "baseline"))
        mlflow.log_metric("val_explosion_f1", val_f1)

    return clf


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict for MLflow param logging (max depth=2)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_dict(v, key))
        else:
            out[key] = v
    return out
