"""Tests for seismoforensics.data.catalog."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from seismoforensics.data.catalog import (
    CatalogFetcher,
    _compute_query_hash,
    _normalise_magnitude,
    EXPLOSION_EVENTTYPES,
)


# ---------------------------------------------------------------------------
# Unit tests — magnitude normalisation
# ---------------------------------------------------------------------------
class TestNormaliseMagnitude:
    def test_preferred_type_returned_unchanged(self):
        val, typ, nonstandard = _normalise_magnitude(4.5, "Mw", ["Mw", "ML"])
        assert val == pytest.approx(4.5)
        assert typ == "Mw"
        assert nonstandard is False

    def test_case_insensitive_match(self):
        val, typ, nonstandard = _normalise_magnitude(3.0, "mw", ["Mw", "ML"])
        assert typ == "Mw"
        assert nonstandard is False

    def test_nonstandard_type_flagged(self):
        val, typ, nonstandard = _normalise_magnitude(5.0, "mb", ["Mw", "ML"])
        assert nonstandard is True
        assert typ == "mb"

    def test_none_magnitude_returns_nan(self):
        import math
        val, _, _ = _normalise_magnitude(None, "Mw", ["Mw"])
        assert math.isnan(val)


# ---------------------------------------------------------------------------
# Unit tests — query hash
# ---------------------------------------------------------------------------
class TestQueryHash:
    def test_hash_is_deterministic(self):
        params = {"starttime": "2010-01-01", "endtime": "2020-01-01", "minmag": 2.0}
        h1 = _compute_query_hash(params)
        h2 = _compute_query_hash(params)
        assert h1 == h2

    def test_different_params_give_different_hash(self):
        h1 = _compute_query_hash({"minmag": 2.0})
        h2 = _compute_query_hash({"minmag": 3.0})
        assert h1 != h2

    def test_hash_is_16_chars(self):
        h = _compute_query_hash({"x": 1})
        assert len(h) == 16


# ---------------------------------------------------------------------------
# Unit tests — QC flags
# ---------------------------------------------------------------------------
class TestCatalogQCFlags:
    """Test that depth_suspicious and magnitude_type_nonstandard flags work."""

    def _make_fetcher(self, extra: dict | None = None) -> CatalogFetcher:
        cfg: dict[str, Any] = {
            "client": "USGS",
            "starttime": "2020-01-01T00:00:00",
            "endtime": "2020-01-02T00:00:00",
            "minlatitude": 32.0, "maxlatitude": 49.0,
            "minlongitude": -125.0, "maxlongitude": -104.0,
            "minmagnitude": 2.0, "maxmagnitude": 8.5,
            "eventtypes": ["earthquake", "quarry blast"],
            "explosion_max_depth_km": 20.0,
            "preferred_magnitude_types": ["Mw", "ML"],
            "collapse_explosion_subtypes": True,
        }
        if extra:
            cfg.update(extra)
        return CatalogFetcher(cfg)

    def _make_mock_event(
        self,
        event_id: str = "us7000test",
        depth_m: float = 5000.0,
        mag: float = 3.5,
        mag_type: str = "Mw",
        event_type: str = "earthquake",
    ) -> MagicMock:
        event = MagicMock()
        event.resource_id = MagicMock()
        event.resource_id.__str__ = lambda self: f"quakeml:earthquake.usgs.gov/{event_id}"

        origin = MagicMock()
        origin.time = MagicMock()
        origin.time.datetime = datetime(2020, 1, 1, 12, 0, 0)
        origin.depth = depth_m
        origin.latitude = 38.0
        origin.longitude = -120.0

        magnitude = MagicMock()
        magnitude.mag = mag
        magnitude.magnitude_type = mag_type

        event.preferred_origin = lambda: origin
        event.origins = [origin]
        event.preferred_magnitude = lambda: magnitude
        event.magnitudes = [magnitude]
        event.event_type = event_type
        return event

    def test_deep_explosion_flagged_suspicious(self):
        fetcher = self._make_fetcher()
        mock_event = self._make_mock_event(
            depth_m=50_000.0,  # 50 km → suspicious for an explosion
            event_type="quarry blast",
        )
        entry = fetcher._parse_event(mock_event, "quarry blast")
        assert entry is not None
        assert entry.depth_suspicious is True

    def test_shallow_explosion_not_suspicious(self):
        fetcher = self._make_fetcher()
        mock_event = self._make_mock_event(
            depth_m=2_000.0,  # 2 km → normal for surface blast
            event_type="quarry blast",
        )
        entry = fetcher._parse_event(mock_event, "quarry blast")
        assert entry is not None
        assert entry.depth_suspicious is False

    def test_earthquake_label_correct(self):
        fetcher = self._make_fetcher()
        mock_event = self._make_mock_event(event_type="earthquake")
        entry = fetcher._parse_event(mock_event, "earthquake")
        assert entry is not None
        assert entry.class_label == "earthquake"
        assert entry.event_subtype is None

    def test_explosion_subtype_collapsed_to_explosion(self):
        fetcher = self._make_fetcher()
        mock_event = self._make_mock_event(event_type="quarry blast")
        entry = fetcher._parse_event(mock_event, "quarry blast")
        assert entry is not None
        assert entry.class_label == "explosion"
        assert entry.event_subtype == "quarry blast"

    def test_nonstandard_magnitude_type_flagged(self):
        fetcher = self._make_fetcher()
        mock_event = self._make_mock_event(mag_type="mb")
        entry = fetcher._parse_event(mock_event, "earthquake")
        assert entry is not None
        assert entry.magnitude_type_nonstandard is True

    def test_standard_magnitude_type_not_flagged(self):
        fetcher = self._make_fetcher()
        mock_event = self._make_mock_event(mag_type="Mw")
        entry = fetcher._parse_event(mock_event, "earthquake")
        assert entry is not None
        assert entry.magnitude_type_nonstandard is False


# ---------------------------------------------------------------------------
# Integration test (skipped in CI)
# ---------------------------------------------------------------------------
@pytest.mark.integration
def test_catalog_live_fetch_small_window():
    """Smoke test: fetch a small real catalog window from USGS."""
    import os
    if not os.getenv("SEISMOFORENSICS_RUN_INTEGRATION"):
        pytest.skip("Set SEISMOFORENSICS_RUN_INTEGRATION=1 to run integration tests.")

    cfg: dict[str, Any] = {
        "client": "USGS",
        "starttime": "2020-01-01T00:00:00",
        "endtime": "2020-01-02T00:00:00",
        "minlatitude": 32.0, "maxlatitude": 49.0,
        "minlongitude": -125.0, "maxlongitude": -104.0,
        "minmagnitude": 4.0, "maxmagnitude": 8.5,
        "eventtypes": ["earthquake"],
        "fdsn_limit": 10,
        "explosion_max_depth_km": 20.0,
        "preferred_magnitude_types": ["Mw", "ML"],
        "collapse_explosion_subtypes": True,
    }
    fetcher = CatalogFetcher(cfg)
    df = fetcher.fetch()
    assert isinstance(df, pd.DataFrame)
    # May be empty for a quiet day — just confirm it doesn't crash
    if not df.empty:
        assert "event_id" in df.columns
        assert "class_label" in df.columns
        assert "magnitude" in df.columns
