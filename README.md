# seismoforensics

> Multi-task ML pipeline that classifies seismic events as earthquakes or explosions and estimates magnitude from raw waveform data, using real USGS/EarthScope catalogs and synthetic waveform augmentation.

[![CI](https://github.com/HeetRanpura/seismoforensics/actions/workflows/ci.yml/badge.svg)](https://github.com/HeetRanpura/seismoforensics/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

`seismoforensics` is a research-grade ML pipeline for forensic seismology.  It pulls labeled seismic events from public catalogs, retrieves their raw waveforms from the EarthScope archive, extracts physics-based discriminant features, and trains a multi-task model to jointly:

1. **Classify** each event as an earthquake or an explosion (binary classification).
2. **Estimate magnitude** from the waveform (continuous regression).

The model is evaluated on a **2D performance surface** — F1 and MAE as a function of magnitude bin × epicentral distance bin — rather than a single accuracy number, so we can see exactly where the model is reliable and where it fails.

### Pipeline Architecture

```
USGS ComCat                  EarthScope FDSN
(event catalog)              (waveforms)
       │                            │
       ▼                            ▼
  catalog.py              waveforms.py (cache miniSEED)
       │                            │
       └──────────┬─────────────────┘
                  ▼
           preprocessing.py
       (response removal, QC, SNR)
                  │
                  ▼
          discriminants.py
    (P/S ratio, spectral ratio,
     corner freq, coda duration…)
                  │
           augmentation.py
      (synthetic explosions → train only)
                  │
              splits.py
    (event-level + geo-blocked splits)
                  │
        ┌─────────┴─────────┐
        ▼                   ▼
   backbone.py           GBT baseline
  (1D CNN + physics      (scikit-learn,
    late fusion)          physics feats only)
        │
   ┌────┴────┐
   ▼         ▼
cls_head  reg_head
(explosion (magnitude
  prob)     estimate)
        │
 performance_surface.py
 (2D heatmap: magnitude × distance)
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/HeetRanpura/seismoforensics.git
cd seismoforensics

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install all dependencies
uv sync --all-extras
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env to add EarthScope credentials (only needed for restricted data)
```

### 3. Download the catalog

```bash
uv run python scripts/download_catalog.py --config configs/data.yaml
# → data/catalogs/catalog_<date>_<hash>.parquet
```

### 4. Download waveforms

```bash
uv run python scripts/download_waveforms.py \
    --config configs/data.yaml \
    --catalog data/catalogs/catalog_<date>_<hash>.parquet
# → data/raw/<event_id>/*.mseed
```

### 5. Build dataset (preprocess + features + splits)

```bash
uv run python scripts/build_dataset.py \
    --data-config configs/data.yaml \
    --train-config configs/train.yaml \
    --catalog data/catalogs/catalog_<date>_<hash>.parquet \
    --waveform-log data/raw/retrieval_log.csv
# → data/processed/splits/{random,geo_blocked}/{train,val,test}.parquet
```

### 6. Train

```bash
# Deep multi-task CNN model
uv run python scripts/train.py --model deep

# Classical GBT baseline on physics features only
uv run python scripts/train.py --model baseline
```

### 7. Evaluate

```bash
uv run python scripts/evaluate.py
# → reports/figures/performance_surface_random_<ts>.png
# → reports/figures/performance_surface_geo_blocked_<ts>.png
# → reports/figures/performance_surface_comparison_<ts>.png
```

---

## Running Tests

```bash
# Unit tests only (no network calls)
uv run pytest tests/ -m "not integration" -v

# Integration tests (requires network + SEISMOFORENSICS_RUN_INTEGRATION=1)
SEISMOFORENSICS_RUN_INTEGRATION=1 uv run pytest tests/ -v
```

---

## Configuration

All pipeline parameters live in `configs/`:

| File | Controls |
|---|---|
| `configs/data.yaml` | Catalog query (region, time, magnitude, event types), station radius, QC thresholds, feature bands |
| `configs/model.yaml` | CNN architecture, head dimensions, loss weights (λ_cls, λ_reg), focal loss γ/α, GBT baseline params |
| `configs/train.yaml` | Seed, split fractions, augmentation ratio, training loop, MLflow experiment name |

Override any value via CLI flags in the scripts.

---

## Key Design Decisions

### Data endpoints (2026)
- **Event catalog:** `Client("USGS")` → `earthquake.usgs.gov/fdsnws/event/1/`. EarthScope retired its FDSN event mirror in mid-2026.
- **Waveforms + station metadata:** `Client("EARTHSCOPE")` → `service.earthscope.org`.

### Magnitude scale
Default preference order: `Mw > Mww > Mwb > ML`. Events with only `mb` or `Ms` are flagged; a conversion is applied if documented, never silently averaged.

### Explosion subtypes
All USGS explosion subtypes (quarry blast, mining explosion, chemical explosion, nuclear explosion) are collapsed to a single `"explosion"` class label for the model. The original subtype string is retained in `event_subtype` for stratification and post-hoc analysis.

### Depth as a feature
**Depth is excluded from model inputs by default.** Explosions are essentially always shallow; including depth would allow the model to solve classification trivially via depth alone. An ablation (depth included vs. excluded) is reported explicitly so this shortcut is visible, not hidden.

### Leakage prevention
- Splits are **event-level**: all waveform records from the same event go to the same partition.
- **Geographically blocked split** (K-means on lat/lon) is mandatory alongside the random split to detect station/region shortcut learning.
- Synthetic augmentation is **training-only**: a hard `ValueError` is raised if augmentation is attempted on val or test splits.

---

## Project Structure

```
seismoforensics/
├── configs/            # All pipeline parameters (YAML)
├── data/
│   ├── catalogs/       # Versioned catalog snapshots (Parquet) ← committed
│   ├── raw/            # Cached miniSEED waveforms ← gitignored
│   ├── interim/        # QC'd waveforms ← gitignored
│   └── processed/      # Feature tables + split Parquet ← gitignored
├── src/seismoforensics/
│   ├── data/           # catalog.py, waveforms.py, preprocessing.py, augmentation.py
│   ├── features/       # discriminants.py
│   ├── models/         # backbone.py, heads.py, multitask_model.py
│   ├── training/       # train.py, losses.py, splits.py
│   ├── evaluation/     # metrics.py, performance_surface.py
│   └── utils/          # logging.py, seed.py
├── scripts/            # Thin CLI wrappers
├── tests/              # pytest unit + integration tests
├── notebooks/          # EDA only — no pipeline logic
├── models/             # Trained weights ← gitignored
└── reports/figures/    # Performance surface heatmaps ← gitignored
```

---

## Data Citation

Waveform data provided by [EarthScope Consortium](https://www.earthscope.org/) (formerly IRIS).  
Event catalog data from [USGS Earthquake Hazards Program](https://earthquake.usgs.gov/) — public domain; attribution appreciated.

Please cite the EarthScope [Terms of Service](https://www.earthscope.org/data/policy/) when publishing results derived from this data.

---

## License

MIT — see [LICENSE](LICENSE).
