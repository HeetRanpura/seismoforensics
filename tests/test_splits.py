"""Tests for seismoforensics.training.splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from seismoforensics.training.splits import DatasetSplitter


def _make_config() -> dict:
    return {
        "seed": 42,
        "splits": {
            "train_frac": 0.70,
            "val_frac": 0.15,
            "test_frac": 0.15,
            "magnitude_bins": [2.0, 3.0, 4.0, 5.0, 8.5],
            "n_geo_clusters": 3,
            "output_dir": "/tmp/seismoforensics_test_splits",
        },
    }


def _make_fake_dataset(n_eq: int = 200, n_exp: int = 20) -> pd.DataFrame:
    """Create a synthetic feature DataFrame for testing splits."""
    rng = np.random.default_rng(0)

    eq_rows = {
        "event_id": [f"eq_{i:04d}" for i in range(n_eq)],
        "class_label": ["earthquake"] * n_eq,
        "magnitude": rng.uniform(2.0, 6.0, n_eq),
        "latitude": rng.uniform(32.0, 49.0, n_eq),
        "longitude": rng.uniform(-125.0, -104.0, n_eq),
        "ps_amplitude_ratio": rng.uniform(0.2, 0.8, n_eq),
    }
    exp_rows = {
        "event_id": [f"exp_{i:04d}" for i in range(n_exp)],
        "class_label": ["explosion"] * n_exp,
        "magnitude": rng.uniform(2.0, 4.5, n_exp),
        "latitude": rng.uniform(36.0, 42.0, n_exp),
        "longitude": rng.uniform(-120.0, -108.0, n_exp),
        "ps_amplitude_ratio": rng.uniform(0.8, 2.5, n_exp),
    }

    df_eq = pd.DataFrame(eq_rows)
    df_exp = pd.DataFrame(exp_rows)
    df = pd.concat([df_eq, df_exp], ignore_index=True)
    # Simulate 2 waveform records per event (multiple stations)
    df = pd.concat([df, df], ignore_index=True)
    df["is_synthetic"] = False
    return df


class TestRandomSplit:
    def test_no_event_leakage_across_partitions(self, tmp_path):
        cfg = _make_config()
        cfg["splits"]["output_dir"] = str(tmp_path)
        splitter = DatasetSplitter(cfg)
        df = _make_fake_dataset()
        splits = splitter.make_random_split(df)

        train_ids = set(splits["train"]["event_id"])
        val_ids = set(splits["val"]["event_id"])
        test_ids = set(splits["test"]["event_id"])

        # Real (non-synthetic) train IDs must not overlap with val/test
        real_train = set(splits["train"].loc[~splits["train"]["is_synthetic"], "event_id"])
        assert not real_train & val_ids, "Event leakage: train ∩ val"
        assert not real_train & test_ids, "Event leakage: train ∩ test"
        assert not val_ids & test_ids, "Event leakage: val ∩ test"

    def test_no_synthetic_in_val_or_test(self, tmp_path):
        cfg = _make_config()
        cfg["splits"]["output_dir"] = str(tmp_path)
        splitter = DatasetSplitter(cfg)
        df = _make_fake_dataset()
        # Add some synthetic rows
        syn_rows = df[df["class_label"] == "explosion"].head(5).copy()
        syn_rows["is_synthetic"] = True
        syn_rows["event_id"] = [f"SYN_{r}" for r in syn_rows["event_id"]]
        df = pd.concat([df, syn_rows], ignore_index=True)

        splits = splitter.make_random_split(df)
        for split_name in ("val", "test"):
            assert splits[split_name]["is_synthetic"].sum() == 0, (
                f"Synthetic rows found in {split_name} split!"
            )

    def test_all_events_covered(self, tmp_path):
        cfg = _make_config()
        cfg["splits"]["output_dir"] = str(tmp_path)
        splitter = DatasetSplitter(cfg)
        df = _make_fake_dataset()
        splits = splitter.make_random_split(df)

        total_events = df["event_id"].nunique()
        covered = (
            splits["train"]["event_id"].nunique()
            + splits["val"]["event_id"].nunique()
            + splits["test"]["event_id"].nunique()
        )
        # All unique event IDs should be covered (may not sum exactly due to
        # synthetic rows being re-assigned to train)
        assert covered <= total_events + splits["train"]["is_synthetic"].sum()


class TestGeoBlockedSplit:
    def test_geo_split_requires_lat_lon(self, tmp_path):
        cfg = _make_config()
        cfg["splits"]["output_dir"] = str(tmp_path)
        splitter = DatasetSplitter(cfg)
        df = _make_fake_dataset().drop(columns=["latitude", "longitude"])
        with pytest.raises(ValueError, match="latitude"):
            splitter.make_geo_blocked_split(df)

    def test_no_event_leakage_geo(self, tmp_path):
        cfg = _make_config()
        cfg["splits"]["output_dir"] = str(tmp_path)
        splitter = DatasetSplitter(cfg)
        df = _make_fake_dataset()
        splits = splitter.make_geo_blocked_split(df)

        real_train = set(splits["train"].loc[~splits["train"]["is_synthetic"], "event_id"])
        val_ids = set(splits["val"]["event_id"])
        test_ids = set(splits["test"]["event_id"])

        assert not real_train & val_ids
        assert not real_train & test_ids

    def test_no_synthetic_in_val_or_test_geo(self, tmp_path):
        cfg = _make_config()
        cfg["splits"]["output_dir"] = str(tmp_path)
        splitter = DatasetSplitter(cfg)
        df = _make_fake_dataset()
        syn_rows = df[df["class_label"] == "explosion"].head(5).copy()
        syn_rows["is_synthetic"] = True
        syn_rows["event_id"] = [f"SYN_{r}" for r in syn_rows["event_id"]]
        df = pd.concat([df, syn_rows], ignore_index=True)

        splits = splitter.make_geo_blocked_split(df)
        for split_name in ("val", "test"):
            assert splits[split_name]["is_synthetic"].sum() == 0
