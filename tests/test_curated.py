"""Tests for seismoforensics.data.curated (SeisBench dataset mapping)."""

from __future__ import annotations

import pandas as pd

from seismoforensics.data.curated import SeisBenchLoader, metadata_to_catalog_df


def _fake_pnw_metadata() -> pd.DataFrame:
    """A SeisBench-style metadata table with the columns the mapper reads."""
    return pd.DataFrame(
        [
            {
                "source_id": "uw10564823",
                "source_origin_time": "2015-05-01T00:00:00Z",
                "source_latitude_deg": 47.5,
                "source_longitude_deg": -122.3,
                "source_depth_km": 12.0,
                "source_magnitude": 3.1,
                "source_magnitude_type": "ML",
                "source_type": "earthquake",
            },
            {
                "source_id": "uw10564900",
                "source_origin_time": "2015-06-01T00:00:00Z",
                "source_latitude_deg": 46.9,
                "source_longitude_deg": -119.0,
                "source_depth_km": 0.5,
                "source_magnitude": 1.8,
                "source_magnitude_type": "ML",
                "source_type": "explosion",
            },
            {
                "source_id": "uw10565000",
                "source_origin_time": "2015-07-01T00:00:00Z",
                "source_latitude_deg": 46.2,
                "source_longitude_deg": -122.2,
                "source_depth_km": 0.0,
                "source_magnitude": 1.2,
                "source_magnitude_type": "ML",
                "source_type": "surface event",  # not in label_map → dropped
            },
        ]
    )


PNW_LABEL_MAP = {"earthquake": "earthquake", "explosion": "explosion"}


class TestMetadataToCatalog:
    def test_only_mapped_types_kept(self):
        df = metadata_to_catalog_df(_fake_pnw_metadata(), "PNW", PNW_LABEL_MAP)
        # earthquake + explosion kept; surface event dropped.
        assert len(df) == 2
        assert set(df["class_label"]) == {"earthquake", "explosion"}

    def test_event_id_namespaced(self):
        df = metadata_to_catalog_df(_fake_pnw_metadata(), "PNW", PNW_LABEL_MAP)
        assert all(eid.startswith("pnw:") for eid in df["event_id"])

    def test_source_tag(self):
        df = metadata_to_catalog_df(_fake_pnw_metadata(), "PNW", PNW_LABEL_MAP)
        assert (df["source"] == "seisbench:PNW").all()

    def test_explosion_subtype_and_flags(self):
        df = metadata_to_catalog_df(_fake_pnw_metadata(), "PNW", PNW_LABEL_MAP)
        exp = df[df["class_label"] == "explosion"].iloc[0]
        assert exp["event_subtype"] == "explosion"
        assert not exp["depth_suspicious"]  # 0.5 km is shallow

    def test_deep_explosion_flagged(self):
        meta = _fake_pnw_metadata()
        meta.loc[1, "source_depth_km"] = 40.0  # implausibly deep for a blast
        df = metadata_to_catalog_df(meta, "PNW", PNW_LABEL_MAP)
        exp = df[df["class_label"] == "explosion"].iloc[0]
        assert bool(exp["depth_suspicious"])

    def test_max_events_cap(self):
        df = metadata_to_catalog_df(_fake_pnw_metadata(), "PNW", PNW_LABEL_MAP, max_events=1)
        assert len(df) == 1

    def test_schema_matches_catalog_columns(self):
        df = metadata_to_catalog_df(_fake_pnw_metadata(), "PNW", PNW_LABEL_MAP)
        for col in (
            "event_id",
            "class_label",
            "magnitude",
            "latitude",
            "longitude",
            "source",
            "event_subtype",
            "depth_suspicious",
        ):
            assert col in df.columns


class TestSeisBenchLoader:
    def test_disabled_returns_empty_without_importing_seisbench(self):
        # enabled=False must not require the optional seisbench dependency.
        loader = SeisBenchLoader({"enabled": False, "datasets": [{"name": "PNW"}]})
        assert loader.load().empty

    def test_enabled_but_no_datasets_returns_empty(self):
        loader = SeisBenchLoader({"enabled": True, "datasets": []})
        assert loader.load().empty
