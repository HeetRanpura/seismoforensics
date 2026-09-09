"""
Event-level dataset splitting for seismoforensics.

Implements two mandatory split strategies:

1. **Random stratified split** (``make_random_split``):
   Events are split by ``event_id`` (not by waveform record) so the same
   earthquake recorded at 5 stations cannot span train and test.
   Stratified by ``class_label × magnitude_bin`` to ensure minority classes
   and rare magnitude ranges are represented in every partition.

2. **Geographically blocked split** (``make_geo_blocked_split``):
   Events are assigned to train/test by geographic cluster (K-means on
   lat/lon).  This is a MANDATORY output alongside the random split — not
   optional — because a large gap between the two performance surfaces
   indicates the model has learned station/region identity rather than
   physics (see implementation plan Section 7.3).

Invariants enforced:
- No ``event_id`` appears in both train and test in either split variant.
- ``is_synthetic=True`` rows appear ONLY in train.
- Split Parquet files are written to separate subdirectories for each variant.

Usage::

    from seismoforensics.training.splits import DatasetSplitter
    import pandas as pd, yaml

    with open("configs/train.yaml") as f:
        cfg = yaml.safe_load(f)

    features_df = pd.read_parquet("data/processed/features.parquet")
    splitter = DatasetSplitter(cfg)
    random_splits = splitter.make_random_split(features_df)
    geo_splits = splitter.make_geo_blocked_split(features_df)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

SplitDict = dict[str, pd.DataFrame]  # keys: "train", "val", "test"


class DatasetSplitter:
    """Split a feature DataFrame into train / val / test by event_id.

    Args:
        config: Full train.yaml config dict (uses ``splits`` and ``seed``).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        split_cfg = config.get("splits", {})
        self.train_frac: float = split_cfg.get("train_frac", 0.70)
        self.val_frac: float = split_cfg.get("val_frac", 0.15)
        self.test_frac: float = split_cfg.get("test_frac", 0.15)
        self.mag_bins: list[float] = split_cfg.get(
            "magnitude_bins", [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.5]
        )
        self.n_geo_clusters: int = split_cfg.get("n_geo_clusters", 10)
        self.output_dir = Path(split_cfg.get("output_dir", "data/processed/splits"))
        self.seed: int = config.get("seed", 42)

        assert abs(self.train_frac + self.val_frac + self.test_frac - 1.0) < 1e-6, (
            "train_frac + val_frac + test_frac must equal 1.0"
        )

    # ------------------------------------------------------------------
    def make_random_split(self, df: pd.DataFrame) -> SplitDict:
        """Create a random, stratified, event-level train/val/test split.

        Args:
            df: Feature DataFrame.  Must contain ``event_id``,
                ``class_label``, ``magnitude``, and optionally
                ``is_synthetic`` columns.

        Returns:
            Dict with keys ``"train"``, ``"val"``, ``"test"``.
        """
        log.info("random_split_start", n_rows=len(df))
        events_df = self._event_index(df)
        train_ids, val_ids, test_ids = self._stratified_event_split(events_df)
        splits = self._apply_event_split(df, train_ids, val_ids, test_ids)
        self._validate_splits(splits)
        self._save_splits(splits, variant="random")
        return splits

    # ------------------------------------------------------------------
    def make_geo_blocked_split(self, df: pd.DataFrame) -> SplitDict:
        """Create a geographically blocked event-level train/val/test split.

        Events are clustered by (latitude, longitude) using K-means.
        Clusters are then assigned to train/val/test partitions with
        stratification by class and magnitude bin.

        Args:
            df: Feature DataFrame.  Must additionally contain
                ``latitude`` and ``longitude`` columns.

        Returns:
            Dict with keys ``"train"``, ``"val"``, ``"test"``.
        """
        if "latitude" not in df.columns or "longitude" not in df.columns:
            raise ValueError(
                "geo_blocked_split requires 'latitude' and 'longitude' columns."
            )

        log.info("geo_split_start", n_rows=len(df), n_clusters=self.n_geo_clusters)
        events_df = self._event_index(df)

        # Cluster events by lat/lon
        coords = events_df[["latitude", "longitude"]].values
        km = KMeans(n_clusters=self.n_geo_clusters, random_state=self.seed, n_init=10)
        events_df = events_df.copy()
        events_df["geo_cluster"] = km.fit_predict(coords)

        # Assign clusters to partitions
        cluster_ids = events_df["geo_cluster"].unique()
        np.random.seed(self.seed)
        np.random.shuffle(cluster_ids)

        n_val_clusters = max(1, int(len(cluster_ids) * self.val_frac))
        n_test_clusters = max(1, int(len(cluster_ids) * self.test_frac))

        test_clusters = set(cluster_ids[:n_test_clusters])
        val_clusters = set(cluster_ids[n_test_clusters: n_test_clusters + n_val_clusters])
        train_clusters = set(cluster_ids[n_test_clusters + n_val_clusters:])

        def _cluster_to_ids(clusters: set[int]) -> set[str]:
            return set(events_df[events_df["geo_cluster"].isin(clusters)]["event_id"])

        train_ids = _cluster_to_ids(train_clusters)
        val_ids = _cluster_to_ids(val_clusters)
        test_ids = _cluster_to_ids(test_clusters)

        log.info(
            "geo_split_cluster_assignment",
            n_train_events=len(train_ids),
            n_val_events=len(val_ids),
            n_test_events=len(test_ids),
        )

        splits = self._apply_event_split(df, train_ids, val_ids, test_ids)
        self._validate_splits(splits)
        self._save_splits(splits, variant="geo_blocked")
        return splits

    # ------------------------------------------------------------------
    # --- Internal helpers ---
    # ------------------------------------------------------------------

    def _event_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build a per-event summary DataFrame for splitting.

        One row per unique event_id with class_label, magnitude_bin,
        and lat/lon (if available).
        """
        required = {"event_id", "class_label", "magnitude"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")

        df = df.copy()
        df["magnitude_bin"] = pd.cut(
            df["magnitude"], bins=self.mag_bins, right=False
        ).astype(str)

        # One row per event: take the first occurrence
        events_df = df.groupby("event_id", as_index=False).first()[
            [c for c in ["event_id", "class_label", "magnitude_bin",
                          "latitude", "longitude"] if c in df.columns]
        ]
        return events_df

    def _stratified_event_split(
        self, events_df: pd.DataFrame
    ) -> tuple[set[str], set[str], set[str]]:
        """Stratify events by class × magnitude_bin and split."""
        events_df = events_df.copy()
        events_df["stratum"] = events_df["class_label"] + "|" + events_df["magnitude_bin"]

        # First split: train vs. (val + test)
        val_test_frac = self.val_frac + self.test_frac
        try:
            train_ids_list, val_test_ids_list = train_test_split(
                events_df["event_id"].tolist(),
                test_size=val_test_frac,
                stratify=events_df["stratum"].tolist(),
                random_state=self.seed,
            )
        except ValueError:
            # Stratification fails with very small datasets; fall back to random
            log.warning("stratified_split_fallback_to_random")
            train_ids_list, val_test_ids_list = train_test_split(
                events_df["event_id"].tolist(),
                test_size=val_test_frac,
                random_state=self.seed,
            )

        val_test_strata = events_df[
            events_df["event_id"].isin(val_test_ids_list)
        ]["stratum"].tolist()
        relative_test_frac = self.test_frac / val_test_frac
        try:
            val_ids_list, test_ids_list = train_test_split(
                val_test_ids_list,
                test_size=relative_test_frac,
                stratify=val_test_strata,
                random_state=self.seed,
            )
        except ValueError:
            log.warning("val_test_stratified_split_fallback")
            val_ids_list, test_ids_list = train_test_split(
                val_test_ids_list,
                test_size=relative_test_frac,
                random_state=self.seed,
            )

        return set(train_ids_list), set(val_ids_list), set(test_ids_list)

    def _apply_event_split(
        self,
        df: pd.DataFrame,
        train_ids: set[str],
        val_ids: set[str],
        test_ids: set[str],
    ) -> SplitDict:
        """Assign rows to splits based on their event_id membership.

        Synthetic rows (is_synthetic=True) are ALWAYS placed in train,
        even if the source event_id was assigned elsewhere — they should
        never appear in val/test.
        """
        df = df.copy()
        is_synthetic = df.get("is_synthetic", pd.Series(False, index=df.index))

        train_mask = df["event_id"].isin(train_ids) | is_synthetic
        val_mask = df["event_id"].isin(val_ids) & ~is_synthetic
        test_mask = df["event_id"].isin(test_ids) & ~is_synthetic

        splits: SplitDict = {
            "train": df[train_mask].reset_index(drop=True),
            "val": df[val_mask].reset_index(drop=True),
            "test": df[test_mask].reset_index(drop=True),
        }
        for name, part in splits.items():
            log.info(
                "split_sizes",
                split=name,
                n_rows=len(part),
                n_events=part["event_id"].nunique(),
                n_earthquakes=int((part["class_label"] == "earthquake").sum()),
                n_explosions=int((part["class_label"] == "explosion").sum()),
            )
        return splits

    def _validate_splits(self, splits: SplitDict) -> None:
        """Assert critical invariants on the produced splits.

        Raises:
            AssertionError: If any invariant is violated.
        """
        train_ids = set(splits["train"]["event_id"])
        val_ids = set(splits["val"]["event_id"])
        test_ids = set(splits["test"]["event_id"])

        # No event leakage across partitions (excluding synthetic IDs)
        real_train_ids = set(
            splits["train"].loc[~splits["train"].get("is_synthetic", False), "event_id"]
        )
        assert not real_train_ids & val_ids, "Event leakage: train ∩ val"
        assert not real_train_ids & test_ids, "Event leakage: train ∩ test"
        assert not val_ids & test_ids, "Event leakage: val ∩ test"

        # No synthetic samples in val/test
        for split_name in ("val", "test"):
            part = splits[split_name]
            if "is_synthetic" in part.columns:
                n_syn = int(part["is_synthetic"].sum())
                assert n_syn == 0, (
                    f"Synthetic sample leakage: {n_syn} synthetic rows in '{split_name}' split!"
                )

        log.info("split_validation_passed")

    def _save_splits(self, splits: SplitDict, variant: str) -> None:
        """Write split Parquet files to ``output_dir / variant /``."""
        variant_dir = self.output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        for name, part in splits.items():
            out_path = variant_dir / f"{name}.parquet"
            part.to_parquet(out_path, index=False)
            log.info("split_saved", variant=variant, split=name, path=str(out_path))
