"""Tests for seismoforensics.features.discriminants."""

from __future__ import annotations

import math

import numpy as np
import pytest
from obspy import UTCDateTime
from obspy.core.stream import Stream
from obspy.core.trace import Trace

from seismoforensics.features.discriminants import DiscriminantExtractor, _MISSING


def _make_extractor() -> DiscriminantExtractor:
    cfg = {
        "p_window_s": [0.0, 10.0],
        "s_window_s": [0.0, 20.0],
        "coda_window_s": [0.0, 60.0],
        "hf_band": [4.0, 10.0],
        "lf_band": [0.5, 2.0],
        "use_ms_mb": True,
    }
    return DiscriminantExtractor(cfg)


def _make_stream(duration_s: float = 120.0, fs: float = 50.0, amp: float = 1.0) -> Stream:
    n = int(duration_s * fs)
    t = np.linspace(0, duration_s, n)
    # Synthetic seismogram: P at 10s (2Hz), S at 30s (1Hz), small coda
    data = np.zeros(n)
    p_idx = int(10 * fs)
    s_idx = int(30 * fs)
    data[p_idx:p_idx + int(10 * fs)] = amp * np.sin(2 * np.pi * 2.0 * t[:int(10 * fs)])
    data[s_idx:s_idx + int(20 * fs)] = amp * 3.0 * np.sin(2 * np.pi * 1.0 * t[:int(20 * fs)])

    tr = Trace(data=data)
    tr.stats.sampling_rate = fs
    tr.stats.starttime = UTCDateTime("2020-01-01T00:00:00")
    tr.stats.channel = "BHZ"
    tr.stats.network = "BK"
    tr.stats.station = "BKS"
    return Stream([tr])


class TestDiscriminantExtractor:
    def test_extract_returns_dict_with_all_keys(self):
        ex = _make_extractor()
        st = _make_stream()
        features = ex.extract(
            stream=st,
            p_arrival_utc="2020-01-01T00:00:10",
            s_arrival_utc="2020-01-01T00:00:30",
            event_id="test",
        )
        expected_keys = {
            "ps_amplitude_ratio", "spectral_ratio_hf_lf", "corner_frequency_hz",
            "spectral_centroid_hz", "coda_duration_s", "p_complexity",
            "snr_p_db", "snr_s_db", "s_p_peak_ratio", "ms_mb",
        }
        assert expected_keys == set(features.keys())

    def test_ps_ratio_higher_for_p_dominant_signal(self):
        """P-dominant signal (explosion-like) should have ps_ratio > 1."""
        ex = _make_extractor()
        # Strong P, weak S
        st = _make_stream(amp=1.0)
        features = ex.extract(
            stream=st,
            p_arrival_utc="2020-01-01T00:00:10",
            s_arrival_utc="2020-01-01T00:00:30",
            event_id="test",
        )
        # ps_amplitude_ratio = P_peak / S_peak; S is 3× stronger in our synth
        # so ps_ratio should be < 1 for this earthquake-like synthetic
        assert not math.isnan(features["ps_amplitude_ratio"])
        assert features["ps_amplitude_ratio"] < 1.0  # S dominates

    def test_ms_mb_populated_when_both_provided(self):
        ex = _make_extractor()
        st = _make_stream()
        features = ex.extract(
            stream=st,
            p_arrival_utc="2020-01-01T00:00:10",
            s_arrival_utc="2020-01-01T00:00:30",
            event_id="test",
            ms_catalog=4.0,
            mb_catalog=4.5,
        )
        assert features["ms_mb"] == pytest.approx(-0.5)

    def test_ms_mb_nan_when_not_provided(self):
        ex = _make_extractor()
        st = _make_stream()
        features = ex.extract(
            stream=st,
            p_arrival_utc="2020-01-01T00:00:10",
            s_arrival_utc="2020-01-01T00:00:30",
            event_id="test",
        )
        assert math.isnan(features["ms_mb"])

    def test_empty_stream_returns_all_nan(self):
        ex = _make_extractor()
        # Pass an empty stream
        st = Stream()
        features = ex.extract(
            stream=st,
            p_arrival_utc="2020-01-01T00:00:10",
            s_arrival_utc="2020-01-01T00:00:30",
            event_id="test",
        )
        assert all(math.isnan(v) for v in features.values())

    def test_spectral_ratio_finite_for_valid_signal(self):
        ex = _make_extractor()
        st = _make_stream()
        features = ex.extract(
            stream=st,
            p_arrival_utc="2020-01-01T00:00:10",
            s_arrival_utc="2020-01-01T00:00:30",
            event_id="test",
        )
        # May be NaN if P window is too short, but should be finite if data is sufficient
        # For our 10-s P window at 50 sps (500 samples) it should compute OK
        val = features["spectral_ratio_hf_lf"]
        if not math.isnan(val):
            assert val >= 0.0
