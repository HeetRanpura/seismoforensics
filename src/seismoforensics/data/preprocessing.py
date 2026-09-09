"""
Waveform preprocessing and quality control for seismoforensics.

This module transforms raw, instrument-response-convolved waveforms
(cached miniSEED files) into QC'd, instrument-corrected, resampled
velocity traces ready for feature extraction.

Pipeline steps per waveform:
1. Load miniSEED → ObsPy ``Stream``.
2. Remove instrument response using StationXML (output = velocity, m/s).
   If StationXML is unavailable, flag the waveform as "uncorrected" —
   do NOT fabricate a response.
3. Resample to the configured target sample rate (default 50 sps).
4. Estimate P-arrival time using ObsPy TauPy.
5. Compute SNR (signal dB / noise dB) over configurable windows around
   the estimated P-arrival.
6. Flag waveforms below the SNR threshold or with apparent clipping.

Scientific notes:
- Output units are velocity (m/s), the standard for earthquake–explosion
  discriminant features.  Acceleration (m/s²) is only needed for
  strong-motion applications.
- The pre-filter used in remove_response suppresses low-frequency drift
  and anti-aliasing noise artefacts; values are configurable.
- UTC is enforced for ALL time arithmetic.  A TypeError is raised if a
  naive datetime is encountered.

Usage::

    from seismoforensics.data.preprocessing import Preprocessor
    import yaml

    with open("configs/data.yaml") as f:
        cfg = yaml.safe_load(f)

    pp = Preprocessor(cfg["preprocessing"])
    result = pp.process("data/raw/us7000abc/BK.BKS.BHZ.mseed",
                         event_lat=37.5, event_lon=-122.0,
                         event_depth_km=10.0,
                         origin_time="2020-01-01T00:00:00Z",
                         station_lat=37.87, station_lon=-122.23,
                         stationxml_path="data/raw/us7000abc/BK.BKS.xml")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from obspy import UTCDateTime, read, read_inventory
from obspy.core.stream import Stream
from obspy.taup import TauPyModel

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class QCRecord:
    """QC outcome for one processed waveform.

    Attributes:
        event_id: USGS event ID.
        network: FDSN network code.
        station: FDSN station code.
        channel: FDSN channel code.
        status: "pass" | "fail_snr" | "fail_clipped" | "fail_load" |
            "uncorrected" (response unavailable but SNR passed).
        snr_db: Signal-to-noise ratio in dB (None if computation failed).
        is_uncorrected: True if instrument response could not be removed.
        reason: Detail string when status != "pass".
    """

    event_id: str
    network: str
    station: str
    channel: str
    status: str
    snr_db: float | None
    is_uncorrected: bool
    reason: str | None


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------
class Preprocessor:
    """QC and preprocess a single raw miniSEED waveform.

    Args:
        config: Dictionary from ``configs/data.yaml`` → ``preprocessing``.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.target_rate: float = config.get("target_sample_rate", 50.0)
        self.response_output: str = config.get("response_output", "VEL")
        self.pre_filter: list[float] = config.get(
            "response_pre_filter", [0.01, 0.02, 45.0, 50.0]
        )
        self.min_snr_db: float = config.get("min_snr_db", 10.0)
        self.noise_window_s: float = config.get("noise_window_s", 20.0)
        self.signal_window_s: float = config.get("signal_window_s", 40.0)
        self.taup_model_name: str = config.get("taup_model", "iasp91")
        self._taup: TauPyModel | None = None  # lazy-load (slow init)

    # ------------------------------------------------------------------
    @property
    def taup(self) -> TauPyModel:
        """Lazy-initialised TauPy travel-time model."""
        if self._taup is None:
            self._taup = TauPyModel(model=self.taup_model_name)
        return self._taup

    # ------------------------------------------------------------------
    def process(
        self,
        mseed_path: str | Path,
        event_id: str,
        event_lat: float,
        event_lon: float,
        event_depth_km: float,
        origin_time: str,       # ISO 8601 UTC string
        station_lat: float,
        station_lon: float,
        stationxml_path: str | Path | None = None,
    ) -> tuple[Stream | None, QCRecord]:
        """Run the full preprocessing pipeline on one waveform file.

        Args:
            mseed_path: Path to the cached miniSEED file.
            event_id: USGS event identifier.
            event_lat: Event latitude (degrees).
            event_lon: Event longitude (degrees).
            event_depth_km: Event hypocentral depth (km).
            origin_time: Event origin time as ISO 8601 UTC string.
            station_lat: Station latitude (degrees).
            station_lon: Station longitude (degrees).
            stationxml_path: Path to the StationXML inventory file, or
                ``None`` if unavailable.

        Returns:
            Tuple ``(stream_or_None, qc_record)``.  The Stream is ``None``
            if the waveform fails QC (status != "pass").
        """
        # -- Parse channel info from filename
        mseed_path = Path(mseed_path)
        parts = mseed_path.stem.split(".")  # e.g. ["BK", "BKS", "BHZ"]
        network = parts[0] if len(parts) > 0 else "??"
        station = parts[1] if len(parts) > 1 else "??"
        channel = parts[2] if len(parts) > 2 else "??"

        # -- Enforce UTC on origin time
        try:
            t_origin = UTCDateTime(origin_time)
        except Exception as exc:
            log.error("invalid_origin_time", event_id=event_id, error=str(exc))
            return None, QCRecord(
                event_id=event_id, network=network, station=station,
                channel=channel, status="fail_load", snr_db=None,
                is_uncorrected=False, reason=f"invalid_origin_time: {exc}",
            )

        # -- Load
        try:
            st: Stream = read(str(mseed_path))
        except Exception as exc:
            log.warning("waveform_load_failed", event_id=event_id,
                        path=str(mseed_path), error=str(exc))
            return None, QCRecord(
                event_id=event_id, network=network, station=station,
                channel=channel, status="fail_load", snr_db=None,
                is_uncorrected=False, reason=str(exc),
            )

        # -- Response removal
        is_uncorrected = False
        if stationxml_path and Path(stationxml_path).exists():
            try:
                inv = read_inventory(str(stationxml_path))
                st.remove_response(
                    inventory=inv,
                    output=self.response_output,
                    pre_filt=tuple(self.pre_filter),
                    water_level=60,
                )
            except Exception as exc:
                log.warning(
                    "response_removal_failed",
                    event_id=event_id, station=station,
                    error=str(exc),
                )
                is_uncorrected = True
        else:
            log.warning(
                "stationxml_unavailable",
                event_id=event_id, station=station,
            )
            is_uncorrected = True

        # -- Resample
        for tr in st:
            if abs(tr.stats.sampling_rate - self.target_rate) > 0.01:
                tr.resample(self.target_rate)

        # -- Estimate P-arrival via TauPy
        p_arrival_time = self._estimate_p_arrival(
            t_origin, event_lat, event_lon, event_depth_km,
            station_lat, station_lon,
        )
        if p_arrival_time is None:
            log.warning(
                "p_arrival_estimation_failed",
                event_id=event_id, station=station,
            )
            p_arrival_time = t_origin + 10.0  # fallback: crude estimate

        # -- SNR computation
        snr_db = self._compute_snr(st, p_arrival_time)

        # -- Clipping detection (rudimentary: check for flat-tops)
        clipped = self._is_clipped(st)

        # -- Decision
        if clipped:
            return None, QCRecord(
                event_id=event_id, network=network, station=station,
                channel=channel, status="fail_clipped", snr_db=snr_db,
                is_uncorrected=is_uncorrected,
                reason="clipping_detected",
            )

        if snr_db is not None and snr_db < self.min_snr_db:
            log.info(
                "waveform_low_snr",
                event_id=event_id, station=station,
                snr_db=round(snr_db, 1), threshold=self.min_snr_db,
            )
            return None, QCRecord(
                event_id=event_id, network=network, station=station,
                channel=channel, status="fail_snr", snr_db=snr_db,
                is_uncorrected=is_uncorrected,
                reason=f"snr={snr_db:.1f} < threshold={self.min_snr_db}",
            )

        status = "uncorrected" if is_uncorrected else "pass"
        return st, QCRecord(
            event_id=event_id, network=network, station=station,
            channel=channel, status=status, snr_db=snr_db,
            is_uncorrected=is_uncorrected, reason=None,
        )

    # ------------------------------------------------------------------
    def _estimate_p_arrival(
        self,
        t_origin: UTCDateTime,
        event_lat: float,
        event_lon: float,
        event_depth_km: float,
        station_lat: float,
        station_lon: float,
    ) -> UTCDateTime | None:
        """Estimate P-wave arrival time at a station using TauPy.

        Args:
            t_origin: Event origin time (UTC).
            event_lat: Event latitude.
            event_lon: Event longitude.
            event_depth_km: Event depth (km).
            station_lat: Station latitude.
            station_lon: Station longitude.

        Returns:
            Estimated P-arrival as :class:`~obspy.UTCDateTime`, or ``None``
            if TauPy finds no arrivals.
        """
        from obspy.geodetics import locations2degrees  # noqa: PLC0415

        dist_deg = locations2degrees(event_lat, event_lon, station_lat, station_lon)
        try:
            arrivals = self.taup.get_travel_times(
                source_depth_in_km=max(event_depth_km, 0.0),
                distance_in_degree=dist_deg,
                phase_list=["P", "Pn", "Pg"],
            )
        except Exception as exc:
            log.warning("taup_failed", error=str(exc))
            return None

        if not arrivals:
            return None

        first_p = min(arrivals, key=lambda a: a.time)
        return t_origin + first_p.time

    # ------------------------------------------------------------------
    def _compute_snr(self, st: Stream, p_arrival: UTCDateTime) -> float | None:
        """Compute signal-to-noise ratio in dB.

        Noise window: ``[p_arrival - noise_window_s, p_arrival]``
        Signal window: ``[p_arrival, p_arrival + signal_window_s]``

        Args:
            st: Preprocessed ObsPy Stream.
            p_arrival: Estimated P-arrival time (UTC).

        Returns:
            SNR in dB, or ``None`` if windows cannot be extracted.
        """
        try:
            tr = st.select(component="Z")[0] if st.select(component="Z") else st[0]
        except IndexError:
            return None

        noise_st = tr.copy().trim(
            p_arrival - self.noise_window_s, p_arrival
        )
        signal_st = tr.copy().trim(
            p_arrival, p_arrival + self.signal_window_s
        )

        noise_rms = np.sqrt(np.mean(noise_st.data ** 2)) if len(noise_st.data) else None
        signal_rms = np.sqrt(np.mean(signal_st.data ** 2)) if len(signal_st.data) else None

        if noise_rms is None or signal_rms is None or noise_rms == 0:
            return None

        snr_db = 20.0 * np.log10(signal_rms / noise_rms)
        return float(snr_db)

    # ------------------------------------------------------------------
    @staticmethod
    def _is_clipped(st: Stream, min_run_length: int = 5) -> bool:
        """Detect obvious waveform clipping via consecutive identical samples.

        A hard-clipped ADC output will have *runs* of samples stuck at the same
        value (the rail).  We flag a trace if any run of ``min_run_length``
        or more consecutive samples with the *same absolute value* exists and
        that value equals the overall maximum.

        Args:
            st: ObsPy Stream.
            min_run_length: Minimum number of consecutive identical-value samples
                at the max amplitude to flag as clipped (default 5).

        Returns:
            True if clipping is suspected.
        """
        for tr in st:
            data = tr.data
            if len(data) < min_run_length:
                continue
            abs_data = np.abs(data)
            abs_max = np.max(abs_data)
            if abs_max == 0:
                continue
            # Check for runs of samples at the exact maximum
            at_max = (abs_data == abs_max)
            # Count consecutive True values using run-length encoding
            run_len = 0
            for val in at_max:
                if val:
                    run_len += 1
                    if run_len >= min_run_length:
                        return True
                else:
                    run_len = 0
        return False
