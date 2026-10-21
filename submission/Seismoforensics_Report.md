# Seismoforensics: Telling Earthquakes from Explosions with Machine Learning

> **How to use this file.** This is the source material for the written report. Every number comes from the
> executed notebook `Seismoforensics_Submission.ipynb` or from `data/metrics.json`. Sections 6–8 follow the
> report template; sections 1–5 are standard front matter, so rename or merge them to match your own template.
> Figures are referenced by their path in `figures/`. Text marked *[adapt]* needs your own wording or details.

---

## Abstract

Seismic monitoring networks must decide whether a recorded event was a natural earthquake or a man-made
explosion. This project builds a machine-learning pipeline that makes that decision from raw seismic waveforms
and, as a second task, estimates the event's magnitude.

Labelled events come from the USGS ComCat catalogue for the western United States (2010–2023). Waveforms come
from the EarthScope, SCEDC and NCEDC data centres. To stop models from learning shortcuts instead of physics,
each explosion is paired with an earthquake of the same size (median magnitude difference 0.02) from the same
area (median separation 42 km). Both events of a pair are recorded on the same stations, at matched distances.

From 1,162 three-component recordings of 736 events, five classifiers are compared under event-grouped
cross-validation and two test sets: one from familiar regions and one from regions never seen in training. A
compact multi-task 1-D convolutional network (36,867 parameters) that fuses waveforms with 14 physics-based
features performs best, reaching event-level F1 = 0.904 (ROC-AUC 0.952) in-region and F1 = 0.792 (ROC-AUC 0.865)
out-of-region. The classic single-feature P/S-ratio discriminant scores F1 = 0.642 and 0.508. Magnitude is
estimated with an event-level mean absolute error of 0.13–0.14 in-region, only modestly better than predicting
the mean, because matching narrows the magnitude range to about M 2–3.

---

## 1. Introduction *[adapt]*

Distinguishing explosions from earthquakes underpins nuclear-test-ban verification, mine-safety monitoring, and
the cleaning of earthquake catalogues, which are polluted by quarry and mining blasts. Analysts traditionally
use hand-crafted discriminants, most famously the ratio of P-wave to S-wave amplitude at high frequency. An
explosion pushes the ground outward roughly equally in all directions and so generates comparatively little
shear (S) energy. An earthquake is slip on a fault and radiates strong S waves.

These discriminants work well for moderate and large events recorded at regional to teleseismic distances.
They are much less reliable for **small events (M < 3) at short distances**, which is exactly where most mining
and quarry blasts occur (Wang et al., 2020). Machine learning can combine many weak cues and learn directly
from waveforms. However, it can also learn *shortcuts*, such as which station recorded the event, where mines
are, or when blasting happens. Those shortcuts inflate accuracy without any understanding of the source.

## 2. Problem Statement and Objectives *[adapt]*

**Problem.** Given the waveforms a seismic station recorded for an event, predict (1) whether the source was an
earthquake or an explosion, and (2) the event's magnitude.

**Objectives.**
1. Build a labelled dataset in which the only systematic difference between classes is the source, not
   location, size, recording station or distance.
2. Extract physically motivated discriminant features alongside raw waveform windows.
3. Compare classical models and a deep multi-task network against meaningful baselines.
4. Measure generalisation to geographic regions absent from training.
5. Keep the full pipeline reproducible and within a 1 GB storage budget.

## 3. Background and Related Work *[adapt]*

- **P/S amplitude and spectral ratios.** Walter, Mayeda & Patton (1995) established phase and spectral ratio
  discriminants on Nevada Test Site data and showed that P/S ratios formed in a fixed frequency band are
  largely magnitude-independent. Their effectiveness at low magnitude and short distance is less clear
  (Wang et al., 2020).
- **Deep learning on waveforms.** Linville, Pankow & Draelos (2019) trained convolutional and recurrent networks
  on spectrograms from the University of Utah network and reproduced analyst labels for quarry blasts versus
  earthquakes with better than 98 % accuracy.
- **Hybrid physics + deep learning.** Kong et al. (2022) combined a deep-learning branch on waveforms with a
  physics-feature branch (high-frequency P/S ratios, M_L − M_C) and found that the hybrid generalises better to
  new regions than deep learning alone. This project's network uses the same late-fusion idea.
- **Shortcut learning and transportability.** Later work stresses that models trained in one region often
  degrade elsewhere, which motivates the out-of-region test set used here.

## 4. Scope and Constraints *[adapt]*

- Region: western United States, 31–50 °N, 126–100 °W. Period: 2010–2023. Magnitude ≥ 2.0.
- Explosion types: explosion, mining explosion, quarry blast, chemical explosion, experimental explosion
  (merged into one class).
- Storage budget: 1 GB. Raw waveforms are never stored; only compact features and windows are kept.
- Compute: one laptop (Apple M4, 16 GB RAM). Neural-network training on the Apple GPU (MPS).

## 5. Tools and Technologies *[adapt]*

Python 3.11; ObsPy 1.5.1 (data access, instrument response, TauP travel times); scikit-learn 1.9.0;
PyTorch 2.14.0; pandas, NumPy, SciPy; Matplotlib. Data services: USGS ComCat FDSN event service; EarthScope,
SCEDC and NCEDC FDSN dataselect and station services.

---

## 6. System Design / Methodology

### 6.1 Overall Architecture

```mermaid
flowchart TD
    A[USGS ComCat<br/>event catalogue] --> B[Clean & label<br/>70,703 events]
    B --> C[Matched pairs<br/>1,070 explosion–earthquake pairs]
    C --> D[Pair-level split<br/>train / in-region test / out-of-region test]
    C --> E[Station selection<br/>same stations for both events]
    E --> F[Waveform download<br/>EarthScope + SCEDC/NCEDC fallback]
    F --> G[Preprocessing<br/>response removal · 50 Hz · 0.5–20 Hz · QC]
    G --> H1[Physics features<br/>14 discriminants]
    G --> H2[Waveform windows<br/>3 × 3000 samples]
    H1 --> I[Leakage control<br/>co-location · distance matching · shortcut audit]
    H2 --> I
    D --> I
    I --> J1[Classical models<br/>LogReg · RF · Gradient boosting]
    I --> J2[Multi-task CNN<br/>waveform + physics fusion]
    J1 --> K[Evaluation<br/>F1 · ROC-AUC · MAE · per-event · per-region]
    J2 --> K
```

*If your report tool does not render Mermaid, redraw this as a block diagram with the same boxes.*

The pipeline has five stages:
1. **Data acquisition.** Catalogue and waveform download.
2. **Preprocessing and feature extraction.** Instrument response removal, quality control, physics features
   and waveform windows.
3. **Leakage control.** Matching, co-location and the shortcut audit.
4. **Modelling.** Tuned classical models and a multi-task CNN.
5. **Evaluation.** Two held-out test sets, at trace and event level.

### 6.2 Dataset Selection

**Sources**

| Data | Provider | Used for |
|---|---|---|
| Event catalogue | USGS ComCat (FDSN event service, CSV) | Labels, magnitude, location, depth |
| Waveforms + instrument responses | EarthScope (IRIS) DMC; SCEDC and NCEDC for Californian networks (CI; NC, BK, BP) | Model inputs |
| Station metadata | EarthScope station service | Selecting stations for each pair |

**Catalogue.** Querying the whole region at magnitude ≥ 2.0 returned 4,408 explosions and 88,911 earthquakes.
Only the 66,350 earthquakes within 100 km of an explosion can be paired, so those were kept (70,758 rows).
Cleaning removed incomplete or duplicate rows and **55 "explosions" deeper than 5 km**, which are almost
certainly mislabelled, leaving **70,703 events: 4,353 explosions and 66,350 earthquakes**.

| Explosion type | Count |
|---|---|
| explosion (generic) | 2,234 |
| mining explosion | 1,731 |
| quarry blast | 376 |
| chemical explosion | 11 |
| experimental explosion | 1 |

**Size and class distribution.** Greedy one-to-one matching produced **1,070 explosion–earthquake pairs
(2,140 events, exactly balanced)**:

| | Earthquakes | Explosions |
|---|---|---|
| Events | 1,070 | 1,070 |
| Mean magnitude | 2.29 | 2.27 |
| Magnitude range | 2.0–3.8 | 2.0–4.0 |
| Mean catalogue depth (km) | 8.81 | −0.50 |

Median separation between paired events is **42 km**, and median magnitude difference is **0.02**
(figure: `figures/dataset_pairs.png`).

After waveform download and the filters in 6.3, the modelling dataset contains **1,162 three-component traces
from 736 events (368 pairs) recorded on 168 stations**, exactly balanced in every partition.

| Partition | Earthquake traces | Explosion traces | Earthquake events | Explosion events |
|---|---|---|---|---|
| Train | 289 | 289 | 178 | 178 |
| Test — in-region | 91 | 91 | 56 | 56 |
| Test — out-of-region | 201 | 201 | 134 | 134 |

**Justification.**
- ComCat is authoritative, public, and analyst-reviewed, and it labels explosion types.
- The western US has dense broadband coverage *and* many mining and quarry blasts.
- Larger public ML datasets were considered and rejected. The PNW AI-ready dataset needs 62.7 GB for its
  waveforms, which exceeds the storage budget. STEAD and INSTANCE contain no explosions.
- Building the dataset from raw services allowed matched pairs, which off-the-shelf datasets do not provide.

**Split strategy** (figure: `figures/split_map.png`).
- Splits are made at the **pair** level, so an explosion and its matched earthquake always fall in the same
  partition, and no event appears in two partitions.
- **Out-of-region test.** Pair midpoints are clustered into 8 geographic regions with k-means; whole regions
  are held out until at least 20 % of pairs are covered (352 of 1,070 pairs).
- **In-region test.** 15 % of the remaining pairs, drawn at random (160 pairs).
- **Training.** The rest (558 pairs). Hyper-parameters are chosen with 5-fold **GroupKFold** (groups = pairs)
  inside the training set. The CNN holds out 15 % of training pairs for early stopping.
- Coverage note: waveforms were downloaded for 760 of the 1,070 pairs; 688 pairs yielded at least one trace.
  Pairs were processed south to north, so latitudes above about 46 °N are under-represented. All three
  partitions remain well populated.

### 6.3 Data Preprocessing and Feature Engineering

**Station selection.** For each pair, a station qualifies if it is within 150 km of *both* events and was
operating at both times. The eight closest qualifying stations are requested. 3,624 broadband stations were
available in and around the region.

**Waveform acquisition.** Each event is downloaded in one bulk request to EarthScope, with instrument responses
attached. California's CI, NC, BK and BP networks archive most waveforms at SCEDC and NCEDC, so stations
EarthScope cannot serve are requested there, topping each event up to four stations. Raw data stays in memory
and is never written to disk.

**Preprocessing chain (per trace).**
1. Merge gaps by interpolation. Reject **clipped** traces, where the peak value repeats over many samples.
2. Remove the mean and linear trend; apply a 5 % taper.
3. **Remove the instrument response** to obtain ground velocity (m/s). Traces without a usable response are
   rejected, because raw counts carry each instrument's fingerprint.
4. Resample to **50 Hz**.
5. Band-pass **0.5–20 Hz** (removes ocean microseism; stays below the 25 Hz Nyquist limit).
6. Compute P and S arrival times with the iasp91 Earth model (TauP). Reject stations where S − P < 2 s,
   because the phases overlap there.
7. Reject traces with P-wave signal-to-noise below 6 dB.

**Outcome of the 9,018 station requests:**

| Outcome | Share | Count |
|---|---|---|
| Kept | 36.0 % | 3,250 |
| No data at any data centre | 46.4 % | 4,183 |
| Low signal-to-noise | 12.7 % | 1,145 |
| Too close (S − P < 2 s) | 4.7 % | 422 |
| Clipped | 0.2 % | 18 |

**Feature extraction.** Two representations are taken from every accepted trace:

*(a) 14 physics features* (vertical component). The P window runs from P to 10 s after it, but ends 0.5 s
before S so no S energy contaminates it.

| Feature | Definition |
|---|---|
| `log_ps_peak` | log₁₀ of P peak ÷ S peak, broadband |
| `log_ps_{1–2, 2–4, 4–8, 8–16}hz` | log₁₀ P/S RMS ratio in four frequency bands |
| `log_hflf_p`, `log_hflf_s` | log₁₀ of 4–10 Hz energy ÷ 0.5–2 Hz energy, in the P and S windows |
| `centroid_p_hz`, `centroid_s_hz` | Power-weighted mean frequency of P and S |
| `coda_s` | Seconds after S until the envelope falls to 2× noise |
| `p_complexity` | log₁₀ of P energy after the first 2 s ÷ energy in the first 2 s |
| `snr_p_db`, `snr_s_db` | Phase RMS ÷ pre-P noise RMS, in dB |
| `log_peak_vel` | log₁₀ peak ground velocity |

*(b) Waveform window.* 60 s of all three components (Z, N, E), starting 5 s before P, at 50 Hz: 3 × 3,000
samples. Each window is scaled to unit peak (float16 would otherwise underflow, since velocities are about
10⁻⁶ m/s); the amplitude survives as `log_peak_vel`. Storage is 18 KB per trace.

**Leakage control (the central methodological step).**

1. **Co-location filter.** A trace is kept only if the same station also recorded the other event of the pair.
   Every station then contributes exactly as many explosion as earthquake traces. 3,250 → **2,134 traces**
   (539 pairs, 209 stations).
2. **Shortcut audit.** Each candidate input is scored on its own with grouped cross-validation (ROC-AUC;
   0.5 = no information).
3. **Distance matching.** Explosion traces were recorded slightly closer to their stations than earthquake
   traces (distance AUC 0.595). High-frequency energy fades with distance, so the strongest features could be
   partly distance in disguise. A station's two traces are kept only if its distances to the two events differ
   by **≤ 15 km**. 2,134 → **1,162 traces**.

Distance-matching trade-off (training set):

| max \|Δdistance\| | Traces kept | Distance AUC | `log_hflf_s` AUC | `centroid_s_hz` AUC |
|---|---|---|---|---|
| none | 1,082 | 0.595 | 0.893 | 0.883 |
| 40 km | 894 | 0.591 | 0.896 | 0.872 |
| 25 km | 758 | 0.597 | 0.884 | 0.869 |
| **15 km** | **578** | **0.577** | **0.873** | **0.850** |
| 10 km | 426 | 0.549 | 0.851 | 0.839 |

The high-frequency features keep almost all of their power as distance information is removed, so their
signal is physical rather than a distance artefact.

Shortcut audit before and after distance matching (training set, single-input ROC-AUC):

| Candidate input | Before | After | Decision |
|---|---|---|---|
| Catalogue depth | 0.956 | 0.913 | **Excluded.** Analysts often fix blast depths at the surface *because* they judged it a blast, so depth partly copies the label |
| Local hour of day | 0.784 | 0.719 | **Excluded.** Mines blast during working hours; a real but non-physical clue that would not transfer to clandestine explosions |
| Event–station distance | 0.595 | 0.577 | **Excluded from classifiers**; used only by the magnitude models |
| Magnitude | 0.557 | 0.532 | Not used as an input; near chance confirms the matching worked |
| Station identity | 0.500 | 0.500 | Not used as an input; exactly chance confirms the co-location filter worked |

Also excluded: network/station codes, latitude/longitude, and event time.

**Missing values.** Only `p_complexity` has missing values (6.4 % of training traces, when the P window is under
2 s). No feature exceeded the 30 % drop threshold. Gaps are imputed with the training-set median *inside* each
model pipeline, so test data never influences imputation.

**Feature selection.** No pair of features exceeded |Spearman ρ| > 0.95 (figure:
`figures/feature_correlation.png`), so all 14 physics features are kept. Single-feature power on the training
set (grouped CV ROC-AUC):

| Feature | AUC | Feature | AUC |
|---|---|---|---|
| `log_hflf_s` | 0.873 | `log_peak_vel` | 0.636 |
| `centroid_s_hz` | 0.850 | `coda_s` | 0.609 |
| `log_hflf_p` | 0.794 | `snr_s_db` | 0.581 |
| `centroid_p_hz` | 0.764 | `p_complexity` | 0.572 |
| `log_ps_8_16hz` | 0.744 | `snr_p_db` | 0.561 |
| `log_ps_4_8hz` | 0.669 | `log_ps_2_4hz` | 0.537 |
| | | `log_ps_peak` | 0.532 |
| | | `log_ps_1_2hz` | 0.485 |

The feature distributions by class are in `figures/feature_distributions.png`.

**Normalisation and encoding.** Labels: explosion = 1, earthquake = 0. Tabular features are standardised by a
`StandardScaler` inside each pipeline, fitted on training folds only. Windows are pre-scaled to unit peak.

**Augmentation (CNN, training only)** (figure: `figures/augmentation_example.png`):
- random time shift of up to ±1 s;
- added Gaussian noise at 1–10 % of peak;
- a 20 % chance of zeroing both horizontal components, mimicking vertical-only stations.

**Polarity flipping is deliberately not used.** An explosion's first motion is upward at every station, so a
flipped explosion would carry a physically impossible signal.

Example input: `figures/example_pair_waveforms.png` shows one station's recordings of both events in a pair.

### 6.4 Model Selection

| Role | Model | Rationale | Inputs |
|---|---|---|---|
| Baseline | Majority class | Floor; scores 50 % on balanced data | — |
| Baseline | **Classic P/S discriminant**: logistic regression on `log_ps_8_16hz` alone | The standard single-number monitoring method (the P/S band with the best training AUC) | 1 |
| Candidate | Logistic regression | Linear, interpretable | 14 |
| Candidate | Random forest | Non-linear interactions; robust to noisy inputs | 14 |
| Candidate | Histogram gradient boosting | Usually strongest on tabular data; handles missing values natively | 14 |
| Candidate | **Multi-task 1-D CNN** | Learns its own features from waveforms, fused with physics features; predicts class and magnitude together | windows + 14 |

**Magnitude models.** Baselines are the training-mean predictor and a **classic magnitude formula**
(linear in log peak velocity and log distance, the form of the Richter local-magnitude scale). Candidates are
Ridge, random-forest and gradient-boosting regressors (14 features + distance) and the CNN's magnitude head.

**Key hyper-parameters (search grids).**
- Logistic regression: C ∈ {0.01, 0.1, 1, 10}
- Random forest (400 trees): max_depth ∈ {None, 8, 16}; min_samples_leaf ∈ {1, 5, 10}; max_features ∈ {sqrt, 0.5}
- Gradient boosting: learning_rate ∈ {0.03, 0.1}; max_depth ∈ {3, 6, None}; max_leaf_nodes ∈ {15, 31}; l2 ∈ {0, 1}
- Ridge: α ∈ {0.1, 1, 10, 100}
- CNN (fixed): channels 16-32-64-64, kernels 7-5-5-3, max-pool ÷4, dropout 0.3, AdamW lr 1e-3, weight decay 1e-4,
  batch 64, ≤ 60 epochs, patience 10, focal γ = 2, α = 0.5, Huber δ = 0.5, λ_reg = 0.5

**CNN architecture.** Four blocks (Conv1d → BatchNorm → ReLU → MaxPool ÷4) reduce the 3 × 3000 window to
64 × 11. Global mean- and max-pooling give a 128-value embedding. The 14 standardised physics features pass
through a 32-unit dense layer and are concatenated (late fusion), then a dense layer of 64 units with
dropout. There are two heads: a classification logit, and a magnitude output that **alone** also receives the
log event–station distance. This keeps the distance shortcut away from the classifier. Total:
**36,867 parameters**, sized deliberately for a dataset of about a thousand traces.

**Event-level decision.** Each event is recorded by several stations, so its score is the mean of its traces'
scores.

### 6.5 Model Training

**Setup.**

| | |
|---|---|
| Hardware | Apple M4 CPU, 16 GB RAM; neural network on Apple GPU (MPS) |
| Software | Python 3.11.15, scikit-learn 1.9.0, PyTorch 2.14.0, ObsPy 1.5.1 |
| Reproducibility | Fixed seed 42 throughout |

**Hyper-parameter tuning.** Grid search (`GridSearchCV`) with 5-fold GroupKFold on the training set. Groups are
pairs, so no fold ever contains half of a pair seen in training. Classifiers are selected on explosion-class F1
and regressors on mean absolute error, then refit on the full training set.

**Cross-validation results (training set, mean ± std over 5 folds):**

| Task | Model | CV score | ± std | CV ROC-AUC | Selected hyper-parameters |
|---|---|---|---|---|---|
| Classifier | Majority class | F1 0.000 | 0.000 | 0.500 | — |
| Classifier | Classic P/S discriminant | F1 0.692 | 0.046 | 0.753 | — |
| Classifier | Logistic regression | F1 0.837 | 0.028 | 0.904 | C = 0.1 |
| Classifier | Random forest | F1 0.839 | 0.053 | 0.912 | max_depth 8, max_features sqrt, min_samples_leaf 1 |
| Classifier | Gradient boosting | F1 0.842 | 0.049 | 0.909 | lr 0.03, max_depth None, max_leaf_nodes 31, l2 0 |
| Regressor | Mean magnitude | MAE 0.168 | 0.030 | — | — |
| Regressor | Classic magnitude formula | MAE 0.171 | 0.032 | — | — |
| Regressor | Ridge | MAE 0.153 | 0.030 | — | α = 100 |
| Regressor | Random forest | MAE 0.141 | 0.026 | — | max_depth 16, min_samples_leaf 5 |
| Regressor | Gradient boosting | MAE 0.142 | 0.024 | — | lr 0.03, max_depth 6 |

**CNN training.**
- **Loss.** L = focal loss (γ = 2) + 0.5 × Huber loss (δ = 0.5 magnitude units). Focal loss concentrates
  training on hard, ambiguous traces; Huber loss is robust to occasional badly-catalogued magnitudes.
- **Optimiser.** AdamW (learning rate 1e-3, weight decay 1e-4) with cosine annealing.
- **Epochs.** Training stopped after 44 epochs; the best epoch was **34**, and its weights were restored.
- **Overfitting controls.** Dropout 0.3, weight decay, training-only augmentation, early stopping on
  validation explosion F1 (patience 10), a small network, and grouped validation.

Training curves (`figures/cnn_training_curves.png`) show training and validation loss falling together, with
validation loss staying at or below training loss. There is no sign of overfitting, partly because augmentation
makes the training batches harder than validation. Validation F1 rises to about 0.85 by epoch 5 and then
improves slowly, peaking at about 0.93 at epoch 34.

### 6.6 Evaluation Metrics

| Metric | What it measures | Why it suits this problem |
|---|---|---|
| **F1 (explosion class)** | Harmonic mean of precision and recall | Primary metric: rises only if explosions are found *and* false alarms are avoided |
| Precision | Share of predicted explosions that are explosions | A false accusation of a blast is costly in monitoring |
| Recall | Share of real explosions found | A missed explosion is the failure the system exists to prevent |
| **ROC-AUC** | Ranking quality over all thresholds | Threshold-free comparison before an operating point is chosen |
| Accuracy | Share of correct labels | Meaningful here because classes are balanced, but hides which error dominates |
| **MAE / RMSE** | Magnitude error in magnitude units | MAE is the typical miss; RMSE penalises large misses. Catalogue magnitudes are themselves uncertain by about ±0.2–0.3 |

Every metric is reported on **both test sets** and at **two levels**: per trace (one station) and per event
(station scores averaged). The test sets were used once, for the final evaluation.

---

## 7. Results and Discussion

### 7.1 Classification results

**Event level (primary):**

| Model | Acc. in | F1 in | Prec. in | Rec. in | AUC in | Acc. out | F1 out | Prec. out | Rec. out | AUC out |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority class | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |
| Classic P/S discriminant | 0.652 | 0.642 | 0.660 | 0.625 | 0.717 | 0.567 | 0.508 | 0.588 | 0.448 | 0.555 |
| Logistic regression | 0.866 | 0.872 | 0.836 | 0.911 | 0.927 | 0.735 | 0.717 | 0.769 | 0.672 | 0.822 |
| Random forest | 0.902 | 0.906 | 0.869 | 0.946 | 0.920 | 0.724 | 0.699 | 0.768 | 0.642 | 0.800 |
| Gradient boosting | 0.875 | 0.881 | 0.839 | 0.929 | 0.928 | 0.728 | 0.707 | 0.765 | 0.657 | 0.798 |
| **Multi-task CNN** | **0.902** | **0.904** | **0.881** | **0.929** | **0.952** | **0.799** | **0.792** | **0.817** | **0.769** | **0.865** |

*"in" = in-region test (112 events); "out" = out-of-region test (268 events).*

**Trace level (single station):**

| Model | Acc. in | F1 in | AUC in | Acc. out | F1 out | AUC out |
|---|---|---|---|---|---|---|
| Classic P/S discriminant | 0.665 | 0.639 | 0.737 | 0.565 | 0.523 | 0.577 |
| Logistic regression | 0.890 | 0.894 | 0.949 | 0.729 | 0.720 | 0.816 |
| Random forest | 0.923 | 0.926 | 0.942 | 0.736 | 0.725 | 0.799 |
| Gradient boosting | 0.879 | 0.883 | 0.954 | 0.731 | 0.722 | 0.799 |
| **Multi-task CNN** | **0.929** | **0.930** | **0.962** | **0.786** | **0.781** | **0.854** |

*(182 traces in-region, 402 out-of-region.)*

Figures: `figures/confusion_matrices.png` (event-level confusion matrices for every model and test set) and
`figures/roc_curves.png`.

### 7.2 Magnitude results (event level)

| Model | MAE in | RMSE in | MAE out | RMSE out |
|---|---|---|---|---|
| Mean magnitude (baseline) | 0.158 | 0.203 | 0.242 | 0.354 |
| Classic magnitude formula | 0.145 | 0.187 | 0.221 | 0.324 |
| Ridge | 0.139 | 0.178 | 0.202 | 0.300 |
| Random forest | 0.131 | 0.171 | 0.199 | 0.295 |
| **Gradient boosting** | **0.128** | **0.171** | **0.197** | **0.291** |
| Multi-task CNN | 0.138 | 0.173 | 0.209 | 0.305 |

Figure: `figures/magnitude_scatter.png`.

### 7.3 Analysis

**Why the multi-task CNN performs best.**
- It is the only model that sees the whole waveform rather than 14 summary numbers, and it also receives
  those physics features. This is the late-fusion design that Kong et al. (2022) found to transfer better to
  new regions.
- Its advantage is largest **out-of-region**: F1 0.792 versus 0.699–0.717 for the tabular models, and
  ROC-AUC 0.865 versus 0.798–0.822. The waveform representation therefore carries information that transfers
  across regions better than the hand-crafted features alone.
- In-region, the random forest matches it on F1 (0.906 vs 0.904), but the CNN ranks events better
  (AUC 0.952 vs 0.920).

**Why the tabular models are close to each other.** Logistic regression, random forest and gradient boosting
reach almost the same cross-validation scores (F1 0.837–0.842) and test scores. The signal is dominated by a
few strong, roughly monotonic features (below), which a linear model already captures.

**What the models learned** (`figures/feature_importance.png`).
- **S-wave frequency content dominates.** `log_hflf_s` alone accounts for a 0.29 drop in gradient-boosting
  ROC-AUC when permuted, followed by `p_complexity` and `centroid_s_hz`. The random forest agrees.
- **Earthquakes carry relatively more high-frequency S energy** than the blasts. In logistic regression,
  higher `log_hflf_s` and `centroid_s_hz` push toward *earthquake*. A plausible explanation is that blasts
  detonate at the surface, where weathered near-surface rock strongly attenuates high frequencies and favours
  low-frequency surface waves, while the earthquakes average 8.8 km depth.
- **The high-frequency P/S ratio behaves as theory predicts.** Higher `log_ps_8_16hz` and `log_ps_4_8hz` push
  toward *explosion*, consistent with explosions generating relatively weak S waves (Walter et al., 1995).
- **Longer, more complex P waves indicate explosions** (`p_complexity` positive). Western-US mining blasts are
  typically ripple-fired, with many charges detonated in sequence, which lengthens the P wave. This is the
  opposite of what a single, impulsive explosion would produce, and shows the model learning the character of
  *mining* blasts specifically.

**Where the models fail.**
1. **Out-of-region generalisation.** Every model loses 10–20 F1 points on unseen regions. Recall suffers
   most (CNN 0.929 → 0.769): in new regions, more explosions are mistaken for earthquakes. Local geology
   changes how waves propagate, and the blasting practices of different mines differ.
2. **Larger, more distant events** (`figures/performance_surface.png`). CNN accuracy is 0.81–0.91 for
   M 2.0–2.5 at every distance, but falls to 0.59 (n = 17) and 0.38 (n = 13) for M 3.0–3.5 beyond 100 km. These
   cells are small, but they suggest the model is least reliable in the regime that is rarest in training.
3. **The classic P/S discriminant nearly fails out-of-region** (F1 0.508, AUC 0.555, close to chance). This
   matches reports that P/S ratios are unreliable for small events at short distances (Wang et al., 2020),
   which is exactly this dataset's regime (M ≈ 2–3, < 150 km).
4. **Magnitude.** The best regressor improves on the trivial mean predictor by only about 0.03 magnitude units
   (MAE 0.128 vs 0.158 in-region). Matching narrowed the magnitude range to about M 2–3, so there is little
   variance to explain, and the errors already sit inside catalogue magnitude uncertainty (about ±0.2–0.3).
   Out-of-region, all models under-predict by about 0.12–0.15 magnitude units. The held-out regions contain
   somewhat larger events than training, and the models regress toward the training mean.

### 7.4 Comparison with the literature

| Study | Setting | Reported result | This project |
|---|---|---|---|
| Walter, Mayeda & Patton (1995) | NTS explosions vs earthquakes; P/S and spectral ratios, 0.5–6 Hz | Established P/S discriminants, effective for larger events | The P/S feature still points the right way, but alone it reaches only F1 0.51–0.64 for M 2–3 |
| Wang et al. (2020) | Controlled explosions vs earthquakes near Mount St. Helens | P/S ratios effective for M ≥ 4 at ≥ 200 km; less clear at low magnitude and short distance | Consistent: the single-feature P/S baseline is close to chance out-of-region |
| Linville, Pankow & Draelos (2019) | Utah quarry blasts vs earthquakes; CNN/RNN on spectrograms | Analyst labels reproduced at > 98 % accuracy | 90.2 % in-region, 79.9 % out-of-region (event level) |
| Kong et al. (2022) | Hybrid deep learning + physics features | Better generalisation to new regions than deep learning alone | Same fusion design; the fused CNN generalises best out-of-region |

**Why the accuracies are not directly comparable to Linville et al. (2019).** That study used one regional
network, events whose size, location, recording station and timing were *not* controlled, and random splits.
This project deliberately removes those cues and tests on unseen regions, which are harder conditions. Under
the shortcut audit, catalogue depth alone scores AUC 0.96 and hour of day 0.78; a model allowed to use such
cues would score much higher here too, without learning anything about the source.

### 7.5 Check on events after the training period

Eleven events from June 2024 to August 2025, after the training data, were downloaded and classified through the same pipeline. Three were Wyoming mine blasts, in an area with no training pairs, and eight were randomly sampled regional earthquakes (M 2.6–3.4). All eleven were classified correctly: the earthquakes received P(explosion) 0.14–0.45 and the blasts 0.53–0.75, with one usable station per blast. The M 3.6–3.7 blasts' magnitudes were underestimated (about 2.3–2.6), because training magnitudes lie mostly between 2 and 3.

### 7.6 Limitations

1. **Dataset size.** 1,162 traces from 736 events, a consequence of strict matching and filtering
   (3,250 → 2,134 → 1,162 traces).
2. **Incomplete download.** 760 of 1,070 pairs were downloaded; northern latitudes (> 46 °N) are
   under-represented.
3. **Region- and type-specific.** Western-US mining and quarry blasts only. The model has never seen nuclear,
   underground or single-charge explosions, and its `p_complexity` cue is specific to ripple-fired blasts.
4. **Labels.** ComCat explosion labels are analyst judgements and can be wrong. 55 deep "explosions" were
   removed, but shallow mislabels remain possible.
5. **Residual shortcut.** Distance information is reduced (AUC 0.577) but not zero after matching, and it is
   excluded from the classifiers. Depth and hour of day remain strong but are excluded by design.
6. **Narrow magnitude range** limits the magnitude task.
7. **One random seed, no repeated test splits.** Test-set metrics have no confidence intervals. With 112 and
   268 test events, differences of a few F1 points between the tabular models are within noise.

---

## 8. Conclusion *[adapt]*

This project built a fully reproducible pipeline that downloads, processes and models seismic data to
discriminate explosions from earthquakes. It is designed so that models cannot succeed through shortcuts.
Matched pairs, co-located stations and matched distances reduced station identity to exactly chance
(AUC 0.500) and magnitude to near chance (0.53). The models therefore had to learn from the source signal itself.

Under these controls, a compact multi-task CNN fusing three-component waveforms with 14 physics features
identified explosions with event-level F1 0.904 in familiar regions and 0.792 in unseen ones. That
substantially outperforms both the classic P/S discriminant (0.642 and 0.508) and tuned classical models
out-of-region. The learned cues are physically interpretable: S-wave frequency content, the high-frequency P/S
ratio, and the drawn-out P waves of ripple-fired mining blasts.

The main remaining weakness is generalisation to new regions, where recall drops to 0.77.

**Future work.**
1. Complete the download (310 northern pairs) and widen the magnitude range.
2. Add explosion labels from other regions and agencies (for example the ISC bulletin) to test transfer.
3. Repeat evaluation over several seeds and splits for confidence intervals.
4. Use region-adaptive training or domain adaptation for the out-of-region gap.
5. Add spectrogram or attention-based architectures, and Grad-CAM-style interpretation of the CNN.

---

## References

- Kong, Q., Wang, R., Walter, W. R., Pyle, M., Koper, K., & Schmandt, B. (2022). Combining deep learning with
  physics based features in explosion-earthquake discrimination. *Geophysical Research Letters*, 49(13),
  e2022GL098645. https://doi.org/10.1029/2022GL098645
- Linville, L., Pankow, K., & Draelos, T. (2019). Deep learning models augment analyst decisions for event
  discrimination. *Geophysical Research Letters*, 46(7), 3643–3651. https://doi.org/10.1029/2018GL081119
- Walter, W. R., Mayeda, K. M., & Patton, H. J. (1995). Phase and spectral ratio discrimination between NTS
  earthquakes and explosions. Part I: Empirical observations. *Bulletin of the Seismological Society of
  America*, 85(4), 1050–1067. https://doi.org/10.1785/BSSA0850041050
- Wang, R., Schmandt, B., & Kiser, E. (2020). Seismic discrimination of controlled explosions and earthquakes
  near Mount St. Helens using P/S ratios. *Journal of Geophysical Research: Solid Earth*, 125.
  https://doi.org/10.1029/2020JB020338 *[verify author list and volume before submitting]*
- U.S. Geological Survey. ANSS Comprehensive Earthquake Catalog (ComCat). https://earthquake.usgs.gov/data/comcat/
- Krischer, L., et al. (2015). ObsPy: A bridge for seismology into the scientific Python ecosystem.
  *Computational Science & Discovery*, 8, 014003.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal loss for dense object detection.
  *Proceedings of ICCV*.

---

## Appendix A — Submission contents

| File | What it is |
|---|---|
| `Seismoforensics_Submission.ipynb` | The complete, executed project notebook: sections 6.2–6.6, a score summary and an event-classification demo; 65 cells (37 code), 18 embedded figures, 0 errors. Self-contained |
| `README.md` | How to run the notebook and which demo inputs to show |
| `Seismoforensics_Report.md` | This document |
| `data/catalog_wus.parquet` | ComCat events: 4,408 explosions + 66,350 nearby earthquakes (70,758 rows) |
| `data/stations_wus.parquet` | Broadband station metadata: network, station, location, operating dates (3,624 stations) |
| `data/pairs.parquet` | The 1,070 matched pairs with separation, Δmagnitude, midpoint, region and split |
| `data/features.parquet` | 3,250 traces: event and station metadata, the 14 physics features, and `window_index` |
| `data/windows.npy` | Waveform windows, shape (3250, 3, 3000), float16 |
| `data/build_stats.json` | Outcome counts for every station request during the download |
| `data/build_progress.log` | Timestamped download progress log |
| `data/metrics.json` | Every result: dataset size, cross-validation, test metrics, CNN configuration |
| `data/_build_checkpoint.pkl` | Download resume state (60 MB). Only needed to finish the remaining pairs; safe to delete |
| `figures/*.png` | 13 figures (Appendix B) |

## Appendix B — Figure guide

| Figure | Report section | Shows |
|---|---|---|
| `dataset_pairs.png` | 6.2 | Map of paired events; magnitude histograms by class; pair separations |
| `split_map.png` | 6.2 | Geographic train / in-region / out-of-region split |
| `trace_dataset.png` | 6.2 / 6.3 | Distance by class, P-wave SNR, explosion vs earthquake traces per station |
| `example_pair_waveforms.png` | 6.3 | One station's three-component recordings of an explosion and its matched earthquake |
| `feature_correlation.png` | 6.3 | Spearman correlation between the 14 physics features |
| `feature_distributions.png` | 6.3 | Six strongest features by class |
| `augmentation_example.png` | 6.3 | Original vs augmented waveform |
| `cnn_training_curves.png` | 6.5 / 7 | Loss, validation F1 and validation MAE per epoch; best epoch marked |
| `confusion_matrices.png` | 7 | Event-level confusion matrices, all models, both test sets |
| `roc_curves.png` | 7 | ROC curves, both test sets |
| `feature_importance.png` | 7 | Permutation importance (gradient boosting, random forest) and logistic coefficients |
| `magnitude_scatter.png` | 7 | Predicted vs catalogue magnitude, best regressor |
| `performance_surface.png` | 7 | CNN accuracy by magnitude × distance |

## Appendix C — Reproducing the results

1. Install dependencies from the project root: `uv sync --all-extras`.
2. Open `submission/Seismoforensics_Submission.ipynb` with the "Python (seismoforensics)" kernel and run all
   cells. With the cached `data/`, this takes a few minutes.
3. To rebuild from the public services instead, set `REFRESH_CATALOG = True` and/or `REFRESH_WAVEFORMS = True`
   in the setup cell. The waveform build takes several hours, checkpoints every 10 pairs, and resumes after
   interruption.
