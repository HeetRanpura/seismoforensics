"""
Performance surface evaluation for seismoforensics.

Produces the headline evaluation deliverable: 2D heatmaps of model
performance binned by **event magnitude × epicentral distance**.

Two parallel grids are computed:
1. Classification F1 (explosion class) per (magnitude_bin, distance_bin) cell.
2. Magnitude regression MAE per cell.

Both the random-split and geo-blocked-split surfaces are compared side-by-side.
A large gap between the two surfaces is a signal of shortcut learning
(the model has memorised station/region identity rather than physics).

IMPORTANT: This function operates on the test split ONLY, which must
contain no synthetic samples.  An assertion enforces this.

Usage::

    from seismoforensics.evaluation.performance_surface import PerformanceSurface
    import pandas as pd, yaml

    with open("configs/train.yaml") as f:
        cfg = yaml.safe_load(f)

    surface = PerformanceSurface(cfg["evaluation"])

    # test_df must have columns: class_label, magnitude, epicentral_distance_km,
    #                            pred_prob, pred_magnitude, is_synthetic (all False)
    fig = surface.plot_and_save(
        test_df=test_df,
        split_variant="random",
        output_dir="reports/figures",
    )
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from seismoforensics.evaluation.metrics import evaluate_classification, evaluate_regression
from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)


class PerformanceSurface:
    """Compute and plot 2D performance surfaces binned by magnitude × distance.

    Args:
        config: Dictionary from ``configs/train.yaml`` → ``evaluation`` section.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.mag_bins: list[float] = config.get(
            "magnitude_bins", [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.5]
        )
        self.dist_bins: list[float] = config.get(
            "distance_bins", [0, 50, 100, 150, 200, 300, 500, 1000]
        )
        self.figures_dir = Path(config.get("figures_dir", "reports/figures"))

    # ------------------------------------------------------------------
    def compute(self, test_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Compute per-cell classification F1 and regression MAE.

        Args:
            test_df: Test split DataFrame.  Must contain:
                - ``class_label``: "earthquake" | "explosion"
                - ``magnitude``: float
                - ``epicentral_distance_km``: float
                - ``pred_prob``: model explosion probability (float in [0,1])
                - ``pred_magnitude``: model magnitude prediction (float)
                - ``is_synthetic``: bool (must all be False for test data)

        Returns:
            Dict with keys ``"f1"`` and ``"mae"`` — each is a DataFrame with
            shape ``[n_mag_bins, n_dist_bins]``, indexed by bin labels.

        Raises:
            AssertionError: If synthetic samples are found in test_df.
        """
        # Invariant: no synthetic samples in test evaluation
        if "is_synthetic" in test_df.columns:
            n_syn = int(test_df["is_synthetic"].sum())
            assert n_syn == 0, (
                f"Performance surface computation found {n_syn} synthetic samples "
                f"in the test DataFrame.  Synthetic data must NEVER appear in evaluation."
            )

        df = test_df.copy()

        # Bin magnitudes and distances
        df["mag_bin"] = pd.cut(df["magnitude"], bins=self.mag_bins, right=False)
        df["dist_bin"] = pd.cut(
            df["epicentral_distance_km"], bins=self.dist_bins, right=False
        )

        mag_labels = [str(b) for b in df["mag_bin"].cat.categories]
        dist_labels = [str(b) for b in df["dist_bin"].cat.categories]

        f1_grid = np.full((len(mag_labels), len(dist_labels)), float("nan"))
        mae_grid = np.full((len(mag_labels), len(dist_labels)), float("nan"))

        for i, mag_cat in enumerate(df["mag_bin"].cat.categories):
            for j, dist_cat in enumerate(df["dist_bin"].cat.categories):
                cell = df[(df["mag_bin"] == mag_cat) & (df["dist_bin"] == dist_cat)]
                if len(cell) < 3:
                    # Too few samples for reliable estimate
                    continue

                labels = (cell["class_label"] == "explosion").astype(int).values
                probs = cell["pred_prob"].values
                preds_mag = cell["pred_magnitude"].values
                true_mag = cell["magnitude"].values

                cls_m = evaluate_classification(probs, labels)
                reg_m = evaluate_regression(preds_mag, true_mag)

                f1_grid[i, j] = cls_m["f1_exp"]
                mae_grid[i, j] = reg_m["mae"]

                log.info(
                    "surface_cell",
                    mag_bin=str(mag_cat), dist_bin=str(dist_cat),
                    n=len(cell), f1_exp=round(f1_grid[i, j], 3),
                    mae=round(mae_grid[i, j], 3) if not np.isnan(mae_grid[i, j]) else None,
                )

        f1_df = pd.DataFrame(f1_grid, index=mag_labels, columns=dist_labels)
        mae_df = pd.DataFrame(mae_grid, index=mag_labels, columns=dist_labels)

        return {"f1": f1_df, "mae": mae_df}

    # ------------------------------------------------------------------
    def plot_and_save(
        self,
        test_df: pd.DataFrame,
        split_variant: str,
        output_dir: str | Path | None = None,
        timestamp: str | None = None,
    ) -> plt.Figure:
        """Compute and save the performance surface heatmap.

        Produces a single figure with two side-by-side heatmaps:
        left = classification F1 (explosion class), right = magnitude MAE.

        Args:
            test_df: Test split DataFrame (see :meth:`compute` for schema).
            split_variant: "random" or "geo_blocked" — embedded in filename.
            output_dir: Output directory (overrides config if provided).
            timestamp: Optional timestamp string for the filename.

        Returns:
            The matplotlib Figure object.
        """
        output_dir = Path(output_dir) if output_dir else self.figures_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        grids = self.compute(test_df)
        f1_df = grids["f1"]
        mae_df = grids["mae"]

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(
            f"Performance Surface — {split_variant} split\n"
            f"(magnitude × epicentral distance)",
            fontsize=13, fontweight="bold",
        )

        # --- F1 heatmap ---
        ax_f1 = axes[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sns.heatmap(
                f1_df.astype(float),
                ax=ax_f1,
                cmap="RdYlGn",
                vmin=0.0, vmax=1.0,
                annot=True, fmt=".2f",
                linewidths=0.5,
                cbar_kws={"label": "F1 (explosion class)"},
            )
        ax_f1.set_title("Classification F1 — Explosion Class", fontsize=11)
        ax_f1.set_xlabel("Epicentral Distance (km)")
        ax_f1.set_ylabel("Magnitude (Mw)")
        ax_f1.tick_params(axis="x", rotation=45)
        ax_f1.tick_params(axis="y", rotation=0)

        # --- MAE heatmap ---
        ax_mae = axes[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sns.heatmap(
                mae_df.astype(float),
                ax=ax_mae,
                cmap="RdYlGn_r",  # reversed: low MAE = green
                annot=True, fmt=".2f",
                linewidths=0.5,
                cbar_kws={"label": "Magnitude MAE"},
            )
        ax_mae.set_title("Magnitude Regression MAE", fontsize=11)
        ax_mae.set_xlabel("Epicentral Distance (km)")
        ax_mae.set_ylabel("Magnitude (Mw)")
        ax_mae.tick_params(axis="x", rotation=45)
        ax_mae.tick_params(axis="y", rotation=0)

        plt.tight_layout()

        ts = f"_{timestamp}" if timestamp else ""
        fname = f"performance_surface_{split_variant}{ts}.png"
        out_path = output_dir / fname
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        log.info("performance_surface_saved", path=str(out_path), split=split_variant)

        return fig

    # ------------------------------------------------------------------
    def compare_splits(
        self,
        random_test_df: pd.DataFrame,
        geo_test_df: pd.DataFrame,
        output_dir: str | Path | None = None,
        timestamp: str | None = None,
    ) -> plt.Figure:
        """Compare random-split vs. geo-blocked-split performance surfaces.

        A large gap between the two surfaces is a signal of shortcut learning.

        Args:
            random_test_df: Test DataFrame from the random split.
            geo_test_df: Test DataFrame from the geo-blocked split.
            output_dir: Output directory.
            timestamp: Optional timestamp string.

        Returns:
            A 2×2 figure: top row = random split (F1, MAE),
            bottom row = geo-blocked split (F1, MAE).
        """
        output_dir = Path(output_dir) if output_dir else self.figures_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        random_grids = self.compute(random_test_df)
        geo_grids = self.compute(geo_test_df)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            "Performance Surface Comparison: Random vs. Geo-Blocked Split\n"
            "Large gap ↔ shortcut learning (station/region identity, not physics)",
            fontsize=12, fontweight="bold",
        )

        configs = [
            (axes[0, 0], random_grids["f1"],  "Random — F1",     "RdYlGn",   0.0, 1.0),
            (axes[0, 1], random_grids["mae"],  "Random — MAE",    "RdYlGn_r", None, None),
            (axes[1, 0], geo_grids["f1"],      "Geo-Blocked — F1","RdYlGn",   0.0, 1.0),
            (axes[1, 1], geo_grids["mae"],     "Geo-Blocked — MAE","RdYlGn_r",None, None),
        ]

        for ax, data, title, cmap, vmin, vmax in configs:
            kw: dict[str, Any] = {"cmap": cmap, "annot": True, "fmt": ".2f",
                                   "linewidths": 0.5}
            if vmin is not None:
                kw["vmin"] = vmin
            if vmax is not None:
                kw["vmax"] = vmax
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sns.heatmap(data.astype(float), ax=ax, **kw)
            ax.set_title(title)
            ax.set_xlabel("Distance (km)")
            ax.set_ylabel("Magnitude (Mw)")
            ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()

        ts = f"_{timestamp}" if timestamp else ""
        fname = f"performance_surface_comparison{ts}.png"
        out_path = output_dir / fname
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        log.info("comparison_surface_saved", path=str(out_path))

        return fig
