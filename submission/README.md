# Seismoforensics: earthquake vs explosion classification

The notebook `Seismoforensics_Submission.ipynb` contains the whole project: data download, preprocessing,
feature engineering, five models, evaluation and a demo. Running it reproduces every score and figure in
the report.

## Run it

You need Python 3.11, [uv](https://docs.astral.sh/uv/) and git.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # install uv (once)
git clone https://github.com/HeetRanpura/seismoforensics.git
cd seismoforensics
uv sync --all-extras                                      # install dependencies
uv run python -m ipykernel install --user --name seismoforensics --display-name "Python (seismoforensics)"
```

**Interactive (recommended for presenting).** Open the notebook in Jupyter Lab, choose the kernel
"Python (seismoforensics)" and select **Run → Run All Cells**:

```bash
uv run --with jupyterlab jupyter lab submission/Seismoforensics_Submission.ipynb
```

**Headless.** Execute every cell and save the outputs into the notebook:

```bash
cd submission
uv run jupyter nbconvert --to notebook --execute --inplace Seismoforensics_Submission.ipynb --ExecutePreprocessor.kernel_name=seismoforensics
```

A full run takes about 2 minutes, plus 3–4 minutes for the live demo cells, which download data. The
downloaded dataset ships in `data/`, so everything except the live demo works without internet.

Scores are written to `data/metrics.json` and figures to `figures/`.

## What you get

Event-level results (explosion-class F1):

| Model | In-region test | Out-of-region test |
|---|---|---|
| Majority class (baseline) | 0.000 | 0.000 |
| Classic P/S discriminant (baseline) | 0.642 | 0.508 |
| Logistic regression | 0.872 | 0.717 |
| Random forest | 0.906 | 0.699 |
| Gradient boosting | 0.881 | 0.707 |
| **Multi-task CNN** | **0.904** | **0.792** |

The "Score summary" cell at the end of section 6.6 shows the full scoreboard (F1, ROC-AUC, precision,
recall, accuracy, magnitude MAE/RMSE) as a table and as `figures/scoreboard.png`.

## Inputs to show (demo section at the end of the notebook)

**Offline: no internet needed.** Set `DEMO_PAIR` in the demo cell, default `312`. Pair 312 is a matched
explosion and earthquake from Nevada, both magnitude 2.0, recorded by the same four stations, in a region
the models never saw during training.

| Event | Truth | CNN P(explosion) | Verdict |
|---|---|---|---|
| `nn00634139` (2018-05-08) | explosion | 0.68 | explosion ✓ |
| `nn00436650` (2014-01-30) | earthquake | 0.22 | earthquake ✓ |

**Live: any USGS event ID, needs internet.** Put IDs in `LIVE_EVENT_IDS`. The event ID is the last part of
an event page URL, e.g. `https://earthquake.usgs.gov/earthquakes/eventpage/us7000nwpk`.

| Event ID | What it is | CNN P(explosion) | Verdict |
|---|---|---|---|
| `us7000nwpk` | Mining explosion, Wright, Wyoming, 2024-12-06, M3.6 | 0.75 | explosion ✓ |
| `uu80097411` | Earthquake, Hildale, Utah, 2024-12-13, M2.7 | 0.14 | earthquake ✓ |

Both are from after the training period, which ends in 2023. The "Live check on recent events" cell runs
eleven such events: three Wyoming mine blasts and eight randomly sampled earthquakes. **All eleven are
classified correctly.**

Two things to know when presenting live events:
- the Wyoming blasts had only one usable station each, so their confidence is moderate (0.53–0.75);
- the models underestimate the magnitude of the M3.6–3.7 blasts (about 2.3–2.6), because training
  magnitudes are mostly between 2 and 3.

## Rebuilding the data from scratch

In the setup cell, set `REFRESH_CATALOG = True` and/or `REFRESH_WAVEFORMS = True`. This needs internet; the
waveform download takes several hours, checkpoints every 10 pairs and resumes if interrupted.

## Troubleshooting

- **"Kernel not found":** run the `ipykernel install` command above, then pick "Python (seismoforensics)".
- **No GPU:** the network falls back to the CPU automatically and takes about a minute to train instead of 16 seconds.
- **Live demo fails:** the USGS or EarthScope services may be briefly unavailable. The cell reports the failure
  and continues; the offline demo is unaffected.
- **Windows:** install uv with `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`; the other steps are the same.
