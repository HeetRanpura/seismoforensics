"""
Evaluation metrics for seismoforensics.

Computes per-class classification metrics (with emphasis on the minority
explosion class) and regression metrics for magnitude estimation.

Includes Expected Calibration Error (ECE) for the classification head
— a well-calibrated probability is more scientifically honest than a
falsely confident hard label on genuinely ambiguous events.

Usage::

    from seismoforensics.evaluation.metrics import evaluate_classification, evaluate_regression
    import numpy as np

    probs = np.array([0.1, 0.9, 0.7, 0.3])
    labels = np.array([0, 1, 1, 0])
    cls_metrics = evaluate_classification(probs, labels, threshold=0.5)

    preds = np.array([3.1, 4.5, 2.8])
    targets = np.array([3.0, 4.7, 2.9])
    reg_metrics = evaluate_regression(preds, targets)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------
def evaluate_classification(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
    n_ece_bins: int = 10,
) -> dict[str, Any]:
    """Compute classification metrics for binary earthquake/explosion task.

    Args:
        probs: Model output probabilities for the positive (explosion) class.
               Shape ``[N]``, values in ``[0, 1]``.
        labels: Ground-truth binary labels (0=earthquake, 1=explosion).
                Shape ``[N]``.
        threshold: Decision threshold for hard labels.
        n_ece_bins: Number of bins for ECE computation.

    Returns:
        Dictionary with keys: ``precision_eq``, ``recall_eq``, ``f1_eq``,
        ``precision_exp``, ``recall_exp``, ``f1_exp`` (explosion-class),
        ``f1_macro``, ``roc_auc``, ``ece``, ``confusion_matrix``,
        ``n_explosions``, ``n_earthquakes``, ``threshold``.
    """
    preds = (probs >= threshold).astype(int)
    labels = labels.astype(int)

    metrics: dict[str, Any] = {
        "threshold": threshold,
        "n_earthquakes": int((labels == 0).sum()),
        "n_explosions": int((labels == 1).sum()),
    }

    for cls_id, cls_name in [(0, "eq"), (1, "exp")]:
        metrics[f"precision_{cls_name}"] = float(
            precision_score(labels, preds, pos_label=cls_id, zero_division=0)
        )
        metrics[f"recall_{cls_name}"] = float(
            recall_score(labels, preds, pos_label=cls_id, zero_division=0)
        )
        metrics[f"f1_{cls_name}"] = float(
            f1_score(labels, preds, pos_label=cls_id, zero_division=0)
        )

    metrics["f1_macro"] = float(f1_score(labels, preds, average="macro", zero_division=0))

    # ROC-AUC (requires at least both classes present)
    if len(np.unique(labels)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(labels, probs))
    else:
        metrics["roc_auc"] = float("nan")

    # Confusion matrix
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    metrics["confusion_matrix"] = cm.tolist()

    # Expected Calibration Error
    metrics["ece"] = float(_compute_ece(probs, labels, n_bins=n_ece_bins))

    return metrics


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------
def evaluate_regression(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:
    """Compute magnitude regression metrics.

    Args:
        predictions: Predicted magnitudes, shape ``[N]``.
        targets: Ground-truth magnitudes, shape ``[N]``.

    Returns:
        Dictionary with ``mae``, ``rmse``, ``bias`` (mean signed error),
        ``median_ae``, ``n_valid``.
    """
    # Mask NaN targets
    valid = ~np.isnan(targets) & ~np.isnan(predictions)
    if valid.sum() == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"),
                "median_ae": float("nan"), "n_valid": 0}

    p = predictions[valid]
    t = targets[valid]
    errors = p - t

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "bias": float(np.mean(errors)),
        "median_ae": float(np.median(np.abs(errors))),
        "n_valid": int(valid.sum()),
    }


# ---------------------------------------------------------------------------
# Expected Calibration Error
# ---------------------------------------------------------------------------
def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE).

    Args:
        probs: Predicted explosion probabilities, shape ``[N]``.
        labels: True binary labels (0/1), shape ``[N]``.
        n_bins: Number of equal-width probability bins.

    Returns:
        ECE value (lower is better; 0 = perfectly calibrated).
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (probs >= lo) & (probs < hi)
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)  # include right edge for last bin

        if mask.sum() == 0:
            continue

        bin_acc = float(labels[mask].mean())
        bin_conf = float(probs[mask].mean())
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)

    return ece


# ---------------------------------------------------------------------------
# Serialize metrics to disk
# ---------------------------------------------------------------------------
def save_metrics(metrics: dict[str, Any], output_path: str | Path) -> None:
    """Save a metrics dictionary to a JSON file.

    Args:
        metrics: Metrics dictionary (from :func:`evaluate_classification` or
            :func:`evaluate_regression`).
        output_path: Path to write the JSON file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
