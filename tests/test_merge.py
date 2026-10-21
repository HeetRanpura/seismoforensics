"""Tests for seismoforensics.data.merge (cross-source de-duplication)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from seismoforensics.data.merge import DEFAULT_AUTHORITY, _authority_rank, merge_catalogs


def _row(event_id, source, t, lat, lon, label="earthquake", mag=3.0):
    return {
        "event_id": event_id,
        "source": source,
        "origin_time_utc": t,
        "latitude": lat,
        "longitude": lon,
        "class_label": label,
        "magnitude": mag,
    }


class TestAuthorityRank:
    def test_prefix_match_for_curated(self):
        # "seisbench:PNW" must resolve to the "seisbench" bucket.
        assert _authority_rank("seisbench:PNW", DEFAULT_AUTHORITY) == 3

    def test_gt_beats_isc_beats_comcat(self):
        r_gt = _authority_rank("iaspei_gt", DEFAULT_AUTHORITY)
        r_isc = _authority_rank("isc", DEFAULT_AUTHORITY)
        r_cc = _authority_rank("comcat", DEFAULT_AUTHORITY)
        assert r_gt < r_isc < r_cc

    def test_unknown_source_sorts_last(self):
        assert _authority_rank("mystery", DEFAULT_AUTHORITY) == len(DEFAULT_AUTHORITY)


class TestMergeCatalogs:
    def test_duplicate_across_sources_collapses_to_one(self):
        t = datetime(2020, 1, 1, 12, 0, 0, tzinfo=UTC)
        df = pd.DataFrame(
            [
                _row("us123", "comcat", t, 38.0, -120.0),
                _row("isc999", "isc", t + timedelta(seconds=3), 38.02, -120.01),
            ]
        )
        out = merge_catalogs(df)
        assert len(out) == 1
        # ISC is more authoritative than ComCat → its row wins.
        assert out.iloc[0]["source"] == "isc"
        assert set(out.iloc[0]["merged_sources"]) == {"comcat", "isc"}
        assert len(out.iloc[0]["merged_event_ids"]) == 2

    def test_distinct_events_not_merged(self):
        t = datetime(2020, 1, 1, 12, 0, 0, tzinfo=UTC)
        df = pd.DataFrame(
            [
                _row("a", "comcat", t, 38.0, -120.0),
                # Same time but ~400 km away → different event.
                _row("b", "comcat", t, 41.5, -120.0),
            ]
        )
        out = merge_catalogs(df)
        assert len(out) == 2

    def test_far_in_time_not_merged(self):
        t = datetime(2020, 1, 1, 12, 0, 0, tzinfo=UTC)
        df = pd.DataFrame(
            [
                _row("a", "comcat", t, 38.0, -120.0),
                _row("b", "isc", t + timedelta(minutes=5), 38.0, -120.0),
            ]
        )
        out = merge_catalogs(df)
        assert len(out) == 2

    def test_explosion_label_preserved(self):
        t = datetime(2020, 1, 1, 12, 0, 0, tzinfo=UTC)
        df = pd.DataFrame(
            [
                _row("q1", "comcat", t, 40.0, -112.0, label="explosion"),
                _row("q1b", "isc", t + timedelta(seconds=2), 40.0, -112.0, label="explosion"),
            ]
        )
        out = merge_catalogs(df)
        assert len(out) == 1
        assert out.iloc[0]["class_label"] == "explosion"

    def test_exact_duplicates_always_collapse(self):
        """Byte-identical rows must merge no matter where they sit in sort order.

        Regression: the clustering loop unioned original DataFrame indices while
        looking up sorted positions, so identical rows survived de-duplication
        and unrelated events could be merged instead.
        """
        base = datetime(2020, 1, 1, 12, 0, 0, tzinfo=UTC)
        rows = []
        # 30 well-separated events, each duplicated exactly once.
        for k in range(30):
            t = base + timedelta(hours=k)
            for _copy in range(2):
                rows.append(_row(f"ev{k}", "comcat", t, 30.0 + k, -100.0 + k))
        out = merge_catalogs(pd.DataFrame(rows))
        assert len(out) == 30, "exact duplicates were not collapsed"
        assert out.event_id.duplicated().sum() == 0
        assert set(out.event_id) == {f"ev{k}" for k in range(30)}

    def test_distinct_events_survive_large_batch(self):
        """No distinct event may be silently merged away in a larger batch."""
        base = datetime(2020, 1, 1, tzinfo=UTC)
        rows = [
            _row(f"e{k}", "comcat", base + timedelta(hours=k), 10.0 + k * 0.5, 20.0 + k * 0.5)
            for k in range(50)
        ]
        out = merge_catalogs(pd.DataFrame(rows))
        assert len(out) == 50

    def test_missing_column_raises(self):
        df = pd.DataFrame([{"event_id": "x", "source": "comcat"}])
        with pytest.raises(ValueError, match="missing required columns"):
            merge_catalogs(df)

    def test_empty_input_returns_empty_with_columns(self):
        df = pd.DataFrame(
            columns=["event_id", "origin_time_utc", "latitude", "longitude", "source"]
        )
        out = merge_catalogs(df)
        assert out.empty
        assert "merged_sources" in out.columns
