"""
Physics-based discriminant feature extraction for seismoforensics.

Extracts the classical earthquake-versus-explosion discriminant features
used in forensic/nuclear-monitoring seismology.  All features are computed
per waveform and returned as a flat dictionary → easily assembled into a
Pandas DataFrame row.

Features computed
-----------------
1. ``ps_amplitude_ratio``   — Pg/Lg (or P/S) amplitude ratio.
   Explosions produce stronger high-frequency P relative to S.

2. ``spectral_ratio_hf_lf`` — High-frequency to low-frequency spectral
   energy ratio.  Mueller–Murphy (1971) explosion spectra differ from
   Brune (1970) earthquake spectra in their high-frequency fall-off.

3. ``corner_frequency_hz``  — Estimated source corner frequency via a
   simple log-log spectral fit to the displacement spectrum.
   **Scientific judgment:** a grid-search Brune-model fit would be more
   rigorous; the log-log linear approximation is used here for speed and
   is configurable.

4. ``coda_duration_s``      — Duration of the coda wavetrain (time from
   S-arrival until signal returns to 2× noise level).

5. ``p_complexity``         — Normalized waveform complexity of the P-wave
   window (ratio of zero-crossings to expected for pure sinusoid).

6. ``snr_p_db``             — SNR of the P-wave window (dB).

7. ``snr_s_db``             — SNR of the S-wave window (dB).

8. ``s_p_peak_ratio``       — Peak S-phase amplitude / Peak P-phase amplitude
   (complementary to ps_amplitude_ratio; computed directly on the waveform).

9. ``ms_mb``                — Ms − mb discriminant from catalog magnitudes
   (populated from catalog metadata if available, not from the waveform).
   Explosions tend to have lower Ms relative to mb.

10. ``spectral_centroid_hz`` — Spectral centroid of the P-wave window.
    Explosion source spectra tend to be higher-frequency.

Scientific references
---------------------
- Mueller & Murphy (1971): surface explosion source model.
- Brune (1970): earthquake source spectrum.
- Patton & Taylor (2011): P/S discriminant review.
- Walter et al. (1995): Pn/Lg regional discriminant.

Usage::

    from seismoforensics.features.discriminants import DiscriminantExtractor
    import yaml
    from obspy import read

    with open("configs/data.yaml") as f:
        cfg = yaml.safe_load(f)

    st = read("data/interim/us7000abc/BK.BKS.BHZ.mseed")
    extractor = DiscriminantExtractor(cfg["features"])
    features = extractor.extract(
        stream=st,
        p_arrival_utc="2020-01-01T00:01:10Z",
        s_arrival_utc="2020-01-01T00:01:22Z",
        event_id="us7000abc",
        ms_catalog=None,
        mb_catalog=None,
    )
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from obspy import UTCDateTime
from obspy.core.stream import Stream
from scipy import signal as scipy_signal

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

# Sentinel value for features that cannot be computed
_MISSING = float("nan")


class DiscriminantExtractor:
    """Extract physics-based earthquake/explosion discriminant features.

    Args:
        config: Dictionary from ``configs/data.yaml`` → ``features`` section.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        # Phase window bounds [before_arrival_s, after_arrival_s]
        self.p_win: list[float] = config.get("p_window_s", [0.0, 10.0])
        self.s_win: list[float] = config.get("s_window_s", [0.0, 20.0])
        self.coda_win: list[float] = config.get("coda_window_s", [0.0, 60.0])
        # Spectral ratio frequency bands [f_low, f_high] (Hz)
        self.hf_band: list[float] = config.get("hf_band", [4.0, 10.0])
        self.lf_band: list[float] = config.get("lf_band", [0.5, 2.0])
        self.use_ms_mb: bool = config.get("use_ms_mb", True)

    # ------------------------------------------------------------------
    def extract(
        self,
        stream: Stream,
        p_arrival_utc: str,
        s_arrival_utc: str | None,
        event_id: str,
        ms_catalog: float | None = None,
        mb_catalog: float | None = None,
    ) -> dict[str, float]:
        """Extract all discriminant features from one waveform.

        Args:
            stream: QC'd, instrument-corrected ObsPy Stream (velocity, m/s).
            p_arrival_utc: ISO 8601 UTC string of estimated P-arrival.
            s_arrival_utc: ISO 8601 UTC string of estimated S-arrival,
                or ``None`` if not available.
            event_id: USGS event identifier (for logging).
            ms_catalog: Surface-wave magnitude from catalog (for Ms:mb).
            mb_catalog: Body-wave magnitude from catalog (for Ms:mb).

        Returns:
            Dictionary mapping feature names to float values.
            Missing features are represented as ``float('nan')``.
        """
        t_p = UTCDateTime(p_arrival_utc)
        t_s = UTCDateTime(s_arrival_utc) if s_arrival_utc else None

        # Select vertical component (primary for most discriminants)
        tr_z = self._select_component(stream, "Z")
        if tr_z is None:
            log.warning("no_vertical_component", event_id=event_id)
            return self._empty_features()

        fs = tr_z.stats.sampling_rate  # samples per second

        # Extract phase windows
        p_data = self._trim_window(tr_z, t_p + self.p_win[0], t_p + self.p_win[1])
        s_data = self._trim_window(tr_z, t_s + self.s_win[0], t_s + self.s_win[1]) \
            if t_s else None
        coda_data = self._trim_window(
            tr_z, t_s + self.coda_win[0], t_s + self.coda_win[1]
        ) if t_s else None

        features: dict[str, float] = {}

        # 1. P/S amplitude ratio
        features["ps_amplitude_ratio"] = self._ps_amplitude_ratio(p_data, s_data)

        # 2–3. Spectral features (computed on P window)
        freqs, psd = self._compute_psd(p_data, fs) if p_data is not None else (None, None)
        features["spectral_ratio_hf_lf"] = self._spectral_ratio(freqs, psd)
        features["corner_frequency_hz"] = self._corner_frequency(freqs, psd)
        features["spectral_centroid_hz"] = self._spectral_centroid(freqs, psd)

        # 4. Coda duration
        features["coda_duration_s"] = self._coda_duration(
            tr_z, t_s, coda_data
        ) if t_s and coda_data is not None else _MISSING

        # 5. P-wave complexity
        features["p_complexity"] = self._waveform_complexity(p_data) \
            if p_data is not None else _MISSING

        # 6–7. SNR per phase
        features["snr_p_db"] = self._snr_db(p_data, tr_z, t_p - 15.0, t_p)
        features["snr_s_db"] = self._snr_db(s_data, tr_z, t_p, t_s) \
            if t_s and s_data is not None else _MISSING

        # 8. S/P peak ratio (complementary to ps_amplitude_ratio)
        features["s_p_peak_ratio"] = self._peak_ratio(s_data, p_data)

        # 9. Ms:mb discriminant (from catalog metadata, not waveform)
        if self.use_ms_mb and ms_catalog is not None and mb_catalog is not None:
            features["ms_mb"] = float(ms_catalog) - float(mb_catalog)
        else:
            features["ms_mb"] = _MISSING

        return features

    # ------------------------------------------------------------------
    # --- Individual feature methods ---
    # ------------------------------------------------------------------

    def _ps_amplitude_ratio(
        self, p_data: np.ndarray | None, s_data: np.ndarray | None
    ) -> float:
        """P/S peak amplitude ratio (higher → more explosion-like)."""
        if p_data is None or s_data is None or len(p_data) == 0 or len(s_data) == 0:
            return _MISSING
        p_peak = np.max(np.abs(p_data))
        s_peak = np.max(np.abs(s_data))
        if s_peak == 0:
            return _MISSING
        return float(p_peak / s_peak)

    def _compute_psd(
        self, data: np.ndarray | None, fs: float
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Compute Welch PSD for a data segment."""
        if data is None or len(data) < 16:
            return None, None
        nperseg = min(len(data), int(fs * 4))  # 4-second window or shorter
        try:
            freqs, psd = scipy_signal.welch(data, fs=fs, nperseg=nperseg)
            return freqs, psd
        except Exception as exc:
            log.warning("psd_failed", error=str(exc))
            return None, None

    def _spectral_ratio(
        self, freqs: np.ndarray | None, psd: np.ndarray | None
    ) -> float:
        """High-frequency / low-frequency spectral energy ratio."""
        if freqs is None or psd is None:
            return _MISSING
        from scipy.integrate import trapezoid  # noqa: PLC0415
        hf_mask = (freqs >= self.hf_band[0]) & (freqs <= self.hf_band[1])
        lf_mask = (freqs >= self.lf_band[0]) & (freqs <= self.lf_band[1])
        hf_energy = float(trapezoid(psd[hf_mask], freqs[hf_mask])) if hf_mask.any() else 0.0
        lf_energy = float(trapezoid(psd[lf_mask], freqs[lf_mask])) if lf_mask.any() else 0.0
        if lf_energy == 0:
            return _MISSING
        return float(hf_energy / lf_energy)

    def _corner_frequency(
        self, freqs: np.ndarray | None, psd: np.ndarray | None
    ) -> float:
        """Estimate source corner frequency via log-log linear fit.

        **Scientific judgment flagged:** This uses a simple linear fit on
        log(f) vs log(PSD) to find where the spectrum transitions from flat
        to falling off.  A grid-search Brune-model fit is more rigorous but
        computationally heavier; make this configurable if needed.
        """
        if freqs is None or psd is None or len(freqs) < 4:
            return _MISSING
        # Restrict to [0.1, 20] Hz for fitting
        mask = (freqs > 0.1) & (freqs < 20.0) & (psd > 0)
        if mask.sum() < 4:
            return _MISSING
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            log_f = np.log10(freqs[mask])
            log_p = np.log10(psd[mask])
            # Find frequency at which log-slope steepens past -2 (Brune roll-off)
            slopes = np.gradient(log_p, log_f)
            steep_idx = np.where(slopes < -2.0)[0]
            if len(steep_idx) == 0:
                return _MISSING
            fc_idx = steep_idx[0]
            return float(freqs[mask][fc_idx])

    def _spectral_centroid(
        self, freqs: np.ndarray | None, psd: np.ndarray | None
    ) -> float:
        """Spectral centroid (power-weighted mean frequency) of the P window."""
        if freqs is None or psd is None or psd.sum() == 0:
            return _MISSING
        return float(np.sum(freqs * psd) / np.sum(psd))

    def _coda_duration_s(
        self,
        tr_z: Any,
        t_s: UTCDateTime,
        coda_data: np.ndarray,
    ) -> float:
        """Estimate coda duration: time from S-arrival until near-noise level."""
        return self._coda_duration(tr_z, t_s, coda_data)

    def _coda_duration(
        self, tr_z: Any, t_s: UTCDateTime | None, coda_data: np.ndarray | None
    ) -> float:
        """Estimate coda duration in seconds (S-arrival → 2× noise RMS)."""
        if coda_data is None or len(coda_data) == 0 or t_s is None:
            return _MISSING
        # Noise RMS from 20 s before S
        noise_window = self._trim_window(tr_z, t_s - 20.0, t_s)
        if noise_window is None or len(noise_window) == 0:
            return _MISSING
        noise_rms = np.sqrt(np.mean(noise_window ** 2))
        threshold = 2.0 * noise_rms
        fs = tr_z.stats.sampling_rate
        rms_trace = np.array([
            np.sqrt(np.mean(coda_data[max(0, i - int(fs)):i] ** 2))
            for i in range(int(fs), len(coda_data), int(fs))
        ])
        below = np.where(rms_trace <= threshold)[0]
        if len(below) == 0:
            return float(len(coda_data) / fs)  # coda lasts entire window
        return float(below[0])

    def _waveform_complexity(self, data: np.ndarray | None) -> float:
        """P-wave complexity: zero-crossings normalised by window length.

        Higher complexity → more reverberant source (more earthquake-like).
        Explosions have simpler P-wave trains (fewer zero-crossings for the
        same window length).
        """
        if data is None or len(data) < 4:
            return _MISSING
        zero_crossings = np.sum(np.diff(np.sign(data)) != 0)
        return float(zero_crossings / len(data))

    def _snr_db(
        self,
        signal_data: np.ndarray | None,
        tr_z: Any,
        noise_start: UTCDateTime,
        noise_end: UTCDateTime,
    ) -> float:
        """SNR in dB: 20 * log10(RMS_signal / RMS_noise)."""
        if signal_data is None or len(signal_data) == 0:
            return _MISSING
        noise = self._trim_window(tr_z, noise_start, noise_end)
        if noise is None or len(noise) == 0:
            return _MISSING
        noise_rms = np.sqrt(np.mean(noise ** 2))
        signal_rms = np.sqrt(np.mean(signal_data ** 2))
        if noise_rms == 0:
            return _MISSING
        return float(20.0 * np.log10(signal_rms / noise_rms))

    def _peak_ratio(
        self, s_data: np.ndarray | None, p_data: np.ndarray | None
    ) -> float:
        """S-peak / P-peak amplitude ratio (inverse of ps_amplitude_ratio)."""
        if p_data is None or s_data is None or len(p_data) == 0 or len(s_data) == 0:
            return _MISSING
        p_peak = np.max(np.abs(p_data))
        s_peak = np.max(np.abs(s_data))
        if p_peak == 0:
            return _MISSING
        return float(s_peak / p_peak)

    # ------------------------------------------------------------------
    # --- Helpers ---
    # ------------------------------------------------------------------

    @staticmethod
    def _select_component(stream: Stream, component: str) -> Any | None:
        """Select the first trace matching a component letter."""
        candidates = stream.select(component=component)
        if candidates:
            return candidates[0]
        return stream[0] if len(stream) > 0 else None

    @staticmethod
    def _trim_window(
        tr: Any, t_start: UTCDateTime, t_end: UTCDateTime
    ) -> np.ndarray | None:
        """Trim a trace to [t_start, t_end] and return data array."""
        try:
            trimmed = tr.copy().trim(t_start, t_end)
            if len(trimmed.data) == 0:
                return None
            return trimmed.data.astype(np.float64)
        except Exception:
            return None

    @staticmethod
    def _empty_features() -> dict[str, float]:
        """Return a dict of all-NaN features (used when trace is unavailable)."""
        keys = [
            "ps_amplitude_ratio", "spectral_ratio_hf_lf", "corner_frequency_hz",
            "spectral_centroid_hz", "coda_duration_s", "p_complexity",
            "snr_p_db", "snr_s_db", "s_p_peak_ratio", "ms_mb",
        ]
        return {k: _MISSING for k in keys}
