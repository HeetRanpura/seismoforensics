# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`seismoforensics` is a multi-task ML pipeline for forensic seismology. It pulls labeled seismic events from public catalogs, retrieves raw waveforms, extracts physics-based discriminant features, and trains a model to jointly (1) classify each event as earthquake vs. explosion and (2) estimate its magnitude. Results are reported as a **2D performance surface** (F1 / MAE binned by magnitude × epicentral distance), not a single scalar score.

## Environment & commands

Dependencies are managed with `uv`; Python 3.11. Everything runs via `uv run`.

```bash
uv sync --all-extras                 # install (incl. dev extras)

# Lint / format / type-check (same as CI, in order)
uv run ruff check src/ tests/ scripts/
uv run black --check src/ tests/ scripts/     # drop --check to autoformat
uv run mypy src/seismoforensics/

# Tests
uv run pytest tests/ -m "not integration"     # unit only (no network) — this is what CI runs
uv run pytest tests/test_model.py -v          # single file
uv run pytest tests/test_splits.py::<name>    # single test
SEISMOFORENSICS_RUN_INTEGRATION=1 uv run pytest tests/    # include integration (hits real FDSN endpoints)
```

Line length is 100 (ruff + black). `mypy` is non-strict and excludes `tests/`, `notebooks/`, `scripts/`. CI (`.github/workflows/ci.yml`) runs lint → black-check → mypy → unit tests on every push.

## Pipeline (run in order)

Each stage is a thin CLI wrapper in `scripts/` over library code in `src/seismoforensics/`. Configs drive everything; scripts only wire configs to functions.

1. `scripts/download_catalog.py` — USGS ComCat → versioned catalog Parquet in `data/catalogs/` (**committed**).
2. `scripts/download_waveforms.py` — EarthScope FDSN → cached miniSEED in `data/raw/` (gitignored) + `retrieval_log.csv`.
3. `scripts/build_dataset.py` — preprocess + features + splits → `data/processed/splits/{random,geo_blocked}/{train,val,test}.parquet`.
4. `scripts/train.py --model {deep,baseline}` — train; `-s/--split-dir` selects which split to train on.
5. `scripts/evaluate.py` — performance-surface figures into `reports/figures/`.

## Architecture

- **Data acquisition is split across two providers** (see README "Data endpoints"): events from `Client("USGS")`, waveforms/station metadata from `Client("EARTHSCOPE")`. EarthScope retired its event mirror; don't route event queries through it.
- **Two models, one interface.** `--model deep` = `SeismoForensicsModel` (`models/multitask_model.py`): a 1D-CNN backbone (`models/backbone.py`) over the waveform, **late-fused** with the 10 physics discriminants, feeding two heads (`models/heads.py`) — a classification head (1 logit → sigmoid) and a magnitude regression head. `--model baseline` = a scikit-learn GBT on the physics features **only** (a deliberately physics-only reference point). Both live in `training/train.py` (`train_deep_model` / `train_baseline`).
- **Joint loss** (`training/losses.py`): `λ_cls · FocalLoss + λ_reg · HuberLoss`. Focal loss handles the extreme earthquake/explosion imbalance. All weights (`lambda_cls`, `lambda_reg`, `focal_gamma`, `focal_alpha`, `huber_delta`) come from `configs/model.yaml` — never hardcode them; they're tracked hyperparameters.
- **Physics features are a fixed, ordered contract.** `PHYSICS_FEATURE_COLS` in `training/train.py` must stay in sync with the columns produced by `features/discriminants.py` and with `backbone.n_physics_features` (default 10) in `configs/model.yaml`. Changing the feature set means updating all three.
- **Config layout:** `configs/data.yaml` (catalog query, QC, feature bands), `configs/model.yaml` (architecture, heads, loss weights, GBT params), `configs/train.yaml` (seed, split fractions, augmentation ratio, MLflow experiment). CLI flags override config values.
- **Experiment tracking:** training logs metrics, config, and best checkpoint to MLflow. Early stopping monitors **validation F1 on the explosion (minority) class**, not accuracy.

## Invariants — do not break these

These encode the project's anti-leakage design; tests enforce them.

- **Splits are event-level.** All waveform records from one `event_id` go to the same partition — split by event, never by record.
- **The geo-blocked split is mandatory, not optional.** K-means on lat/lon produces a second split alongside the random one. A large gap between the two performance surfaces is the signal that the model learned station/region identity instead of physics.
- **Synthetic augmentation is train-only.** `is_synthetic=True` rows may appear only in `train`. `data/augmentation.py` raises `ValueError` if augmentation touches val/test.
- **Depth is excluded from model inputs by default.** Explosions are ~always shallow, so depth trivially solves classification. Keep it out of inputs; report the depth-included ablation explicitly rather than silently enabling it.
- **Explosion subtypes collapse to one `"explosion"` label** for training; the original subtype is retained in `event_subtype` for stratification/analysis only.
- **Reproducibility:** `set_global_seed` (from `utils/seed.py`) is called before any data loading or model construction. Preserve that ordering.

## Notes

- `data/catalogs/` is committed (versioned snapshots); `data/raw/`, `data/interim/`, `data/processed/` are gitignored.
- `notebooks/` is for EDA only — no pipeline logic belongs there.
- `recommit.sh` re-initializes git history into staged progressive commits and **force-pushes to `main`**. It is destructive to history — don't run it as part of normal work.
