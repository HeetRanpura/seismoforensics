"""Tests for seismoforensics.data.waveforms."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from seismoforensics.data.waveforms import WaveformFetcher, WaveformRecord


def _make_fetcher(tmp_path: Path) -> WaveformFetcher:
    cfg = {
        "client": "EARTHSCOPE",
        "station_radius_km": 200.0,
        "channels": ["BH?"],
        "pre_origin_s": -30.0,
        "post_origin_s": 300.0,
        "raw_dir": str(tmp_path / "raw"),
        "max_stations_per_event": 3,
        "max_retries": 2,
        "retry_backoff_base": 0.01,  # fast retries for tests
    }
    return WaveformFetcher(cfg)


class TestEpicentralDistanceAzimuth:
    """Epicentral distance computation used inside _fetch_event."""

    def test_distance_zero_for_same_point(self):
        from obspy.geodetics.base import gps2dist_azimuth
        dist_m, _, _ = gps2dist_azimuth(37.0, -120.0, 37.0, -120.0)
        assert dist_m == pytest.approx(0.0, abs=1.0)

    def test_known_distance(self):
        """SF to LA is ~560 km."""
        from obspy.geodetics.base import gps2dist_azimuth
        dist_m, _, _ = gps2dist_azimuth(37.77, -122.42, 34.05, -118.24)
        dist_km = dist_m / 1000.0
        assert 530.0 < dist_km < 600.0


class TestCachingLogic:
    """_fetch_waveform should skip the network if miniSEED already exists."""

    def test_cached_file_returns_skipped_status(self, tmp_path):
        fetcher = _make_fetcher(tmp_path)
        # Create a fake miniSEED file in the cache
        event_dir = tmp_path / "raw" / "us7000test"
        event_dir.mkdir(parents=True)
        mseed = event_dir / "BK.BKS.BHx.mseed"
        mseed.write_bytes(b"fake_mseed_data")

        from obspy import UTCDateTime
        record = fetcher._fetch_waveform(
            client=MagicMock(),
            event_id="us7000test",
            network="BK", station="BKS", location="*", channel="BH?",
            t_start=UTCDateTime("2020-01-01"), t_end=UTCDateTime("2020-01-01T00:05:00"),
            station_lat=37.87, station_lon=-122.23,
            dist_km=100.0, azimuth=180.0,
        )
        assert record.status == "skipped_cached"
        assert record.mseed_path == str(mseed)

    def test_no_data_exception_returns_no_data_status(self, tmp_path):
        from obspy import UTCDateTime
        from obspy.clients.fdsn.header import FDSNNoDataException

        fetcher = _make_fetcher(tmp_path)
        mock_client = MagicMock()
        mock_client.get_waveforms.side_effect = FDSNNoDataException("no data")

        record = fetcher._fetch_waveform(
            client=mock_client,
            event_id="us7000nodata",
            network="BK", station="BKS", location="*", channel="BH?",
            t_start=UTCDateTime("2020-01-01"), t_end=UTCDateTime("2020-01-01T00:05:00"),
            station_lat=37.87, station_lon=-122.23,
            dist_km=100.0, azimuth=180.0,
        )
        assert record.status == "no_data"
        assert record.mseed_path is None
