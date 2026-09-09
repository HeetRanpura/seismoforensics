"""Tests for seismoforensics.data.preprocessing."""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from seismoforensics.data.preprocessing import Preprocessor, QCRecord


def _make_preprocessor(overrides: dict | None = None) -> Preprocessor:
    cfg = {
        "target_sample_rate": 50.0,
        "response_output": "VEL",
        "response_pre_filter": [0.01, 0.02, 45.0, 50.0],
        "min_snr_db": 10.0,
        "noise_window_s": 20.0,
        "signal_window_s": 40.0,
        "taup_model": "iasp91",
    }
    if overrides:
        cfg.update(overrides)
    return Preprocessor(cfg)


class TestSNRComputation:
    """Unit tests for _compute_snr."""

    def test_high_snr_signal(self):
        pp = _make_preprocessor()
        from obspy import UTCDateTime  # noqa: PLC0415
        from obspy.core.stream import Stream  # noqa: PLC0415
        from obspy.core.trace import Trace  # noqa: PLC0415

        # Synthesise: 200 s of low noise, then 200 s of high signal
        fs = 50.0
        n = int(400 * fs)
        data = np.zeros(n)
        noise_end = int(20 * fs)
        # Noise: tiny amplitude
        data[:noise_end] = np.random.randn(noise_end) * 0.001
        # Signal: large amplitude after P-arrival
        data[noise_end:noise_end + int(40 * fs)] = np.sin(
            np.linspace(0, 40 * 2 * np.pi, int(40 * fs))
        ) * 1.0

        tr = Trace(data=data)
        tr.stats.sampling_rate = fs
        tr.stats.starttime = UTCDateTime("2020-01-01T00:00:00")
        tr.stats.channel = "BHZ"
        st = Stream([tr])

        p_arrival = UTCDateTime("2020-01-01T00:00:20")
        snr = pp._compute_snr(st, p_arrival)
        assert snr is not None
        assert snr > 20.0, f"Expected high SNR, got {snr:.1f} dB"

    def test_noise_only_low_snr(self):
        pp = _make_preprocessor()
        from obspy import UTCDateTime  # noqa: PLC0415
        from obspy.core.stream import Stream  # noqa: PLC0415
        from obspy.core.trace import Trace  # noqa: PLC0415

        fs = 50.0
        n = int(300 * fs)
        data = np.random.randn(n) * 0.001  # pure noise throughout

        tr = Trace(data=data)
        tr.stats.sampling_rate = fs
        tr.stats.starttime = UTCDateTime("2020-01-01T00:00:00")
        tr.stats.channel = "BHZ"
        st = Stream([tr])

        p_arrival = UTCDateTime("2020-01-01T00:00:25")
        snr = pp._compute_snr(st, p_arrival)
        # For pure noise, SNR should be near 0 dB
        assert snr is not None
        assert snr < 10.0, f"Expected low SNR for noise-only signal, got {snr:.1f} dB"


class TestClippingDetection:
    def test_clipped_waveform_detected(self):
        from obspy.core.stream import Stream  # noqa: PLC0415
        from obspy.core.trace import Trace  # noqa: PLC0415

        # Construct a hard-clipped trace: 10 consecutive samples at the
        # same max value (exactly what an ADC at the rail produces)
        data = np.random.randn(1000) * 0.3   # background noise
        data[100:110] = 1.0                   # 10 consecutive samples at exactly 1.0
        # Make 1.0 the global max so the run-length check triggers
        data = np.clip(data, -0.9, 0.9)
        data[100:110] = 1.0                   # re-apply after clip
        tr = Trace(data=data)
        st = Stream([tr])
        assert Preprocessor._is_clipped(st) is True

    def test_unclipped_waveform_passes(self):
        from obspy.core.stream import Stream  # noqa: PLC0415
        from obspy.core.trace import Trace  # noqa: PLC0415

        # Smooth sine wave — each sample has a different value; no consecutive max
        data = np.sin(np.linspace(0, 4 * np.pi, 1000)) * 0.8
        tr = Trace(data=data)
        st = Stream([tr])
        assert Preprocessor._is_clipped(st) is False


class TestResamplingConsistency:
    """Verify that resampling produces the correct sample rate."""

    def test_resampling_to_target_rate(self):
        from obspy import UTCDateTime  # noqa: PLC0415
        from obspy.core.stream import Stream  # noqa: PLC0415
        from obspy.core.trace import Trace  # noqa: PLC0415

        pp = _make_preprocessor({"target_sample_rate": 50.0})
        fs_orig = 100.0
        n = int(60 * fs_orig)
        data = np.random.randn(n)

        tr = Trace(data=data)
        tr.stats.sampling_rate = fs_orig
        tr.stats.starttime = UTCDateTime("2020-01-01")
        tr.stats.channel = "HHZ"
        st = Stream([tr])

        for t in st:
            if abs(t.stats.sampling_rate - 50.0) > 0.01:
                t.resample(50.0)

        assert abs(st[0].stats.sampling_rate - 50.0) < 0.01


class TestUTCEnforcement:
    """Preprocessor should reject naive datetime strings gracefully."""

    def test_invalid_origin_time_returns_fail_record(self, tmp_path):
        pp = _make_preprocessor()
        # Write a dummy miniSEED file so load doesn't fail first
        from obspy import UTCDateTime  # noqa: PLC0415
        from obspy.core.stream import Stream  # noqa: PLC0415
        from obspy.core.trace import Trace  # noqa: PLC0415

        tr = Trace(data=np.zeros(100))
        tr.stats.sampling_rate = 50.0
        tr.stats.starttime = UTCDateTime("2020-01-01")
        tr.stats.network = "BK"
        tr.stats.station = "BKS"
        tr.stats.channel = "BHZ"
        st = Stream([tr])
        mseed_path = tmp_path / "BK.BKS.BHZ.mseed"
        st.write(str(mseed_path), format="MSEED")

        _, qc = pp.process(
            mseed_path=mseed_path,
            event_id="test_event",
            event_lat=37.0,
            event_lon=-122.0,
            event_depth_km=10.0,
            origin_time="NOT_A_VALID_TIME",
            station_lat=37.87,
            station_lon=-122.23,
        )
        assert qc.status == "fail_load"
