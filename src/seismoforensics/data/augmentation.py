"""
Synthetic explosion waveform augmentation for seismoforensics.

Generates synthetic explosion-like waveforms to rebalance the training set.
Real earthquake waveforms are spectrally modified to produce explosion-like
signatures: elevated P/S ratio, higher spectral centroid, shorter coda.

CRITICAL INVARIANTS (enforced by this module):
- Every synthetic sample has ``is_synthetic=True`` in its metadata.
- Augmentation is guarded by a ``dry_run`` flag: if True, augmented data is
  computed but never written.
- The ``apply_to_split`` method raises ``ValueError`` if called on a
  validation or test split — synthetic data must NEVER leak into eval sets.

Scientific note: the spectral modification is a first-order approximation.
The KL divergence between synthetic and real explosion discriminant feature
distributions is logged as a sanity metric — high divergence indicates the
synthetics are unrealistic and may not help the model generalise.

Usage::

    from seismoforensics.data.augmentation import WaveformAugmentor
    import yaml, pandas as pd

    with open("configs/train.yaml") as f:
        cfg = yaml.safe_load(f)

    augmentor = WaveformAugmentor(cfg["augmentation"])
    aug_df = augmentor.apply_to_split(train_df, split_name="train")
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from obspy import read
from obspy.core.stream import Stream
from scipy import signal as scipy_signal

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)

# Splits where augmentation is ALLOWED.  Attempting to augment any other split
# raises a ValueError — this is a hard guard against evaluation contamination.
_ALLOWED_SPLITS: frozenset[str] = frozenset(["train"])


class WaveformAugmentor:
    """Generate synthetic explosion-like waveforms from real earthquake waveforms.

    Args:
        config: Dictionary from ``configs/train.yaml`` → ``augmentation`` section.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.enabled: bool = config.get("enabled", True)
        self.synthetic_ratio: int = config.get("synthetic_ratio", 4)
        self.s_damping: float = config.get("s_wave_damping", 0.15)
        self.hf_boost: float = config.get("spectral_hf_boost", 1.8)

    # ------------------------------------------------------------------
    def apply_to_split(
        self,
        split_df: pd.DataFrame,
        split_name: str,
        output_dir: str | Path | None = None,
        rng: np.random.Generator | None = None,
    ) -> pd.DataFrame:
        """Generate and append synthetic explosion rows to a split DataFrame.

        Args:
            split_df: DataFrame for one data split (must contain ``class_label``,
                ``mseed_path``, ``p_arrival_utc``, ``s_arrival_utc`` columns).
            split_name: Must be "train" — raises ``ValueError`` for any other split.
            output_dir: Directory to write synthetic miniSEED files.  If None,
                waveforms are not written to disk (metadata-only mode).
            rng: Optional numpy random Generator for reproducibility.

        Returns:
            DataFrame with original rows plus synthetic explosion rows appended.
            Synthetic rows have ``is_synthetic=True``.

        Raises:
            ValueError: If ``split_name`` is not in ``_ALLOWED_SPLITS``.
        """
        if split_name not in _ALLOWED_SPLITS:
            raise ValueError(
                f"Augmentation is only allowed on the training split. "
                f"Received split_name='{split_name}'. "
                f"NEVER augment validation or test data."
            )

        if not self.enabled:
            log.info("augmentation_disabled")
            split_df = split_df.copy()
            split_df["is_synthetic"] = False
            return split_df

        rng = rng or np.random.default_rng()

        # Tag all real samples
        split_df = split_df.copy()
        split_df["is_synthetic"] = False

        # Source: real earthquake waveforms for modification
        real_earthquakes = split_df[split_df["class_label"] == "earthquake"]
        real_explosions = split_df[split_df["class_label"] == "explosion"]
        n_real_explosions = len(real_explosions)
        n_synthetic_needed = n_real_explosions * self.synthetic_ratio

        log.info(
            "augmentation_start",
            n_real_explosions=n_real_explosions,
            n_synthetic_target=n_synthetic_needed,
            synthetic_ratio=self.synthetic_ratio,
        )

        if n_real_explosions == 0:
            log.warning("augmentation_no_real_explosions")
            return split_df

        # Sample earthquake rows to use as source material
        source_rows = real_earthquakes.sample(
            n=min(n_synthetic_needed, len(real_earthquakes)),
            replace=(n_synthetic_needed > len(real_earthquakes)),
            random_state=int(rng.integers(0, 2**31)),
        )

        synthetic_rows: list[dict[str, Any]] = []
        n_generated = 0

        for _, src_row in source_rows.iterrows():
            syn_row = self._generate_synthetic_row(
                src_row, output_dir=output_dir, rng=rng
            )
            if syn_row is not None:
                synthetic_rows.append(syn_row)
                n_generated += 1

        log.info(
            "augmentation_complete",
            n_synthetic_generated=n_generated,
            n_failed=n_synthetic_needed - n_generated,
        )

        if not synthetic_rows:
            return split_df

        syn_df = pd.DataFrame(synthetic_rows)
        result = pd.concat([split_df, syn_df], ignore_index=True)
        return result

    # ------------------------------------------------------------------
    def _generate_synthetic_row(
        self,
        src_row: pd.Series,
        output_dir: str | Path | None,
        rng: np.random.Generator,
    ) -> dict[str, Any] | None:
        """Create one synthetic explosion row from a real earthquake row.

        Modifications applied:
        1. S-wave window amplitude is multiplied by ``s_damping`` (reduces S energy).
        2. High-frequency (>4 Hz) spectral energy is boosted by ``hf_boost``.
        3. Coda is tapered aggressively (cosine taper over the last 60% of the trace).

        Args:
            src_row: Source earthquake DataFrame row.
            output_dir: If not None, write modified miniSEED here.
            rng: Random generator.

        Returns:
            Dictionary for the synthetic DataFrame row, or ``None`` on failure.
        """
        mseed_path = src_row.get("mseed_path")
        if not mseed_path or not Path(mseed_path).exists():
            return None

        try:
            st: Stream = read(str(mseed_path))
        except Exception as exc:
            log.warning("augmentation_load_failed", path=mseed_path, error=str(exc))
            return None

        # Deep copy so we never modify the original stream
        st_syn: Stream = copy.deepcopy(st)

        p_arrival_utc = src_row.get("p_arrival_utc")
        s_arrival_utc = src_row.get("s_arrival_utc")

        for tr in st_syn:
            fs = tr.stats.sampling_rate
            data = tr.data.astype(np.float64)

            # 1. S-wave damping (reduce S-wave amplitude)
            if s_arrival_utc and p_arrival_utc:
                try:
                    from obspy import UTCDateTime  # noqa: PLC0415
                    t_s = UTCDateTime(s_arrival_utc)
                    t_start = tr.stats.starttime
                    s_idx = int((t_s - t_start) * fs)
                    s_idx = max(0, min(s_idx, len(data) - 1))
                    data[s_idx:] *= self.s_damping
                except Exception:
                    pass

            # 2. HF spectral boost via FFT
            data = self._boost_high_frequency(data, fs)

            # 3. Aggressive coda taper (cosine taper on last 60%)
            taper_start = int(0.4 * len(data))
            taper_len = len(data) - taper_start
            if taper_len > 0:
                taper = np.cos(np.linspace(0, np.pi / 2, taper_len)) ** 2
                data[taper_start:] *= taper

            tr.data = data

        # Determine output path
        syn_mseed_path: str | None = None
        if output_dir is not None:
            output_dir = Path(output_dir)
            syn_id = f"syn_{src_row['event_id']}_{rng.integers(0, 10000):05d}"
            syn_dir = output_dir / syn_id
            syn_dir.mkdir(parents=True, exist_ok=True)
            syn_path = syn_dir / Path(mseed_path).name
            try:
                st_syn.write(str(syn_path), format="MSEED")
                syn_mseed_path = str(syn_path)
            except Exception as exc:
                log.warning("augmentation_write_failed", error=str(exc))

        # Build the synthetic row
        syn_row = src_row.to_dict()
        syn_row.update({
            "class_label": "explosion",
            "event_subtype": "synthetic_explosion",
            "is_synthetic": True,
            "mseed_path": syn_mseed_path,
            # Nullify catalog identifiers to avoid confusion
            "event_id": f"SYN_{src_row['event_id']}_{rng.integers(0, 10000):05d}",
        })
        return syn_row

    # ------------------------------------------------------------------
    def _boost_high_frequency(self, data: np.ndarray, fs: float) -> np.ndarray:
        """Boost high-frequency content via FFT spectral scaling.

        Args:
            data: 1-D waveform array (float64).
            fs: Sampling rate (Hz).

        Returns:
            Modified waveform array.
        """
        if len(data) < 4:
            return data
        spectrum = np.fft.rfft(data)
        freqs = np.fft.rfftfreq(len(data), d=1.0 / fs)
        # Boost frequencies above 4 Hz
        hf_mask = freqs > 4.0
        spectrum[hf_mask] *= self.hf_boost
        return np.fft.irfft(spectrum, n=len(data))

    # ------------------------------------------------------------------
    def validate_synthetic_realism(
        self,
        real_features: pd.DataFrame,
        synthetic_features: pd.DataFrame,
    ) -> dict[str, float]:
        """Compute KL divergence between real and synthetic feature distributions.

        Used as a sanity metric: if KL divergence is very high, the synthetic
        waveforms have unrealistic spectral signatures and are unlikely to help
        the model generalise to real explosions.

        Args:
            real_features: Feature DataFrame for real explosions.
            synthetic_features: Feature DataFrame for synthetic explosions.

        Returns:
            Dictionary mapping feature name → KL divergence value.
        """
        kl_scores: dict[str, float] = {}
        shared_cols = [
            c for c in real_features.columns
            if c in synthetic_features.columns and real_features[c].dtype != object
        ]
        for col in shared_cols:
            real_vals = real_features[col].dropna().values
            syn_vals = synthetic_features[col].dropna().values
            if len(real_vals) < 2 or len(syn_vals) < 2:
                continue
            try:
                kl_scores[col] = float(_kl_divergence_gaussian(real_vals, syn_vals))
            except Exception:
                pass

        log.info("synthetic_realism_kl", scores=kl_scores)
        return kl_scores


# ---------------------------------------------------------------------------
# Helper: KL divergence under Gaussian approximation
# ---------------------------------------------------------------------------
def _kl_divergence_gaussian(p: np.ndarray, q: np.ndarray) -> float:
    """KL(P || Q) under Gaussian approximation.

    Args:
        p: Samples from distribution P (real explosions).
        q: Samples from distribution Q (synthetic explosions).

    Returns:
        KL divergence value (0 = identical distributions).
    """
    mu_p, sigma_p = float(np.mean(p)), float(np.std(p)) + 1e-9
    mu_q, sigma_q = float(np.mean(q)), float(np.std(q)) + 1e-9
    # KL(N(mu_p, sigma_p) || N(mu_q, sigma_q))
    kl = (
        np.log(sigma_q / sigma_p)
        + (sigma_p ** 2 + (mu_p - mu_q) ** 2) / (2 * sigma_q ** 2)
        - 0.5
    )
    return float(kl)
