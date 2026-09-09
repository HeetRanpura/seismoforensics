"""Tests for seismoforensics.data.augmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from seismoforensics.data.augmentation import WaveformAugmentor, _kl_divergence_gaussian


def _make_augmentor(enabled: bool = True) -> WaveformAugmentor:
    cfg = {
        "enabled": enabled,
        "synthetic_ratio": 2,
        "s_wave_damping": 0.15,
        "spectral_hf_boost": 1.8,
    }
    return WaveformAugmentor(cfg)


def _make_split_df(n_eq: int = 20, n_exp: int = 5) -> pd.DataFrame:
    """Create a minimal DataFrame for augmentation testing."""
    eq_rows = {
        "event_id": [f"eq_{i}" for i in range(n_eq)],
        "class_label": ["earthquake"] * n_eq,
        "magnitude": np.random.uniform(2.5, 5.0, n_eq),
        "is_synthetic": [False] * n_eq,
        "mseed_path": [None] * n_eq,  # no real files needed for metadata tests
        "p_arrival_utc": [None] * n_eq,
        "s_arrival_utc": [None] * n_eq,
    }
    exp_rows = {
        "event_id": [f"exp_{i}" for i in range(n_exp)],
        "class_label": ["explosion"] * n_exp,
        "magnitude": np.random.uniform(2.5, 4.0, n_exp),
        "is_synthetic": [False] * n_exp,
        "mseed_path": [None] * n_exp,
        "p_arrival_utc": [None] * n_exp,
        "s_arrival_utc": [None] * n_exp,
    }
    df = pd.concat(
        [pd.DataFrame(eq_rows), pd.DataFrame(exp_rows)], ignore_index=True
    )
    return df


class TestAugmentationGuards:
    def test_augmentation_raises_on_val_split(self):
        aug = _make_augmentor()
        df = _make_split_df()
        with pytest.raises(ValueError, match="training split"):
            aug.apply_to_split(df, split_name="val")

    def test_augmentation_raises_on_test_split(self):
        aug = _make_augmentor()
        df = _make_split_df()
        with pytest.raises(ValueError, match="training split"):
            aug.apply_to_split(df, split_name="test")

    def test_disabled_augmentor_adds_is_synthetic_false_column(self):
        aug = _make_augmentor(enabled=False)
        df = _make_split_df()
        result = aug.apply_to_split(df, split_name="train")
        assert "is_synthetic" in result.columns
        assert result["is_synthetic"].all() == False  # noqa: E712


class TestSyntheticLabeling:
    def test_real_samples_keep_is_synthetic_false(self):
        aug = _make_augmentor()
        df = _make_split_df()
        result = aug.apply_to_split(df, split_name="train")
        # Original rows (where mseed_path is None → _generate skips)
        original = result[result["event_id"].isin(df["event_id"])]
        assert (original["is_synthetic"] == False).all()  # noqa: E712

    def test_hf_boost_increases_high_freq_energy(self):
        """Spectral HF boost should increase energy above 4 Hz."""
        import numpy as np
        from seismoforensics.data.augmentation import WaveformAugmentor

        aug = _make_augmentor()
        rng = np.random.default_rng(0)
        # Low-frequency signal
        fs = 50.0
        t = np.linspace(0, 10, int(10 * fs))
        data = np.sin(2 * np.pi * 1.0 * t)  # 1 Hz signal

        boosted = aug._boost_high_frequency(data, fs)
        # After boost, original 1Hz content should dominate but HF not zero
        assert len(boosted) == len(data)
        # Spectrum of boosted should have more HF energy
        original_fft = np.abs(np.fft.rfft(data))
        boosted_fft = np.abs(np.fft.rfft(boosted))
        freqs = np.fft.rfftfreq(len(data), d=1.0 / fs)
        hf_mask = freqs > 4.0
        # HF energy in boosted should be >= original (it was scaled up)
        assert boosted_fft[hf_mask].sum() >= original_fft[hf_mask].sum()


class TestKLDivergence:
    def test_identical_distributions_near_zero(self):
        rng = np.random.default_rng(42)
        p = rng.normal(0, 1, 1000)
        q = rng.normal(0, 1, 1000)
        kl = _kl_divergence_gaussian(p, q)
        assert kl < 0.1

    def test_different_distributions_high_kl(self):
        rng = np.random.default_rng(42)
        p = rng.normal(0, 1, 1000)
        q = rng.normal(5, 1, 1000)  # mean shifted by 5 sigma
        kl = _kl_divergence_gaussian(p, q)
        assert kl > 5.0
