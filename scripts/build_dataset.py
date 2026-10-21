"""CLI: Stream waveforms, extract features, augment, and write train/val/test splits.

This is the bridge between a labeled catalog and something trainable. It runs
the disk-bounded streaming layer (fetch -> preprocess -> features + window ->
delete raw), attaches the model-input windows, applies training-only synthetic
augmentation, and writes both split variants.

Both split variants are always produced. The random split measures ordinary
generalisation; the geographically blocked split is the control that exposes a
model which has learned station or region identity instead of source physics.
A large gap between the two is the finding, not a nuisance.
"""

from __future__ import annotations

from pathlib import Path

import click
import numpy as np
import pandas as pd
import yaml

from seismoforensics.data.stream import WaveformStreamer
from seismoforensics.training.splits import DatasetSplitter
from seismoforensics.utils.logging import get_logger
from seismoforensics.utils.seed import set_global_seed

log = get_logger(__name__)


@click.command()
@click.option("--data-config", "-d", default="configs/data.yaml", show_default=True)
@click.option("--train-config", "-t", default="configs/train.yaml", show_default=True)
@click.option("--catalog", "-k", required=True, help="Path to catalog Parquet file.")
@click.option(
    "--max-events",
    "-n",
    default=None,
    type=int,
    help="Cap the number of catalog events streamed (MVP / smoke runs).",
)
@click.option(
    "--balance/--no-balance",
    default=True,
    show_default=True,
    help="Sample earthquakes down toward the explosion count before streaming, so "
    "a scarce-class run does not spend its whole budget on earthquakes.",
)
@click.option(
    "--reuse-features",
    is_flag=True,
    default=False,
    help="Skip streaming and reuse an existing features.parquet / windows.npy.",
)
@click.option(
    "--region-box",
    default=None,
    help="Restrict to 'minlat,maxlat,minlon,maxlon'. Streaming only pays off where "
    "stations exist: a globally sampled event is usually oceanic with nothing "
    "inside the search radius.",
)
@click.option(
    "--mixed-stations-only/--all-stations",
    default=True,
    show_default=True,
    help="Keep only traces from stations that recorded BOTH classes. Without this, "
    "station identity is nearly a perfect proxy for the label and the model can "
    "score well by memorising which station saw which kind of event.",
)
@click.option("--no-augment", is_flag=True, default=False, help="Skip synthetic augmentation.")
def main(
    data_config: str,
    train_config: str,
    catalog: str,
    max_events: int | None,
    balance: bool,
    reuse_features: bool,
    region_box: str | None,
    mixed_stations_only: bool,
    no_augment: bool,
) -> None:
    """Build train/val/test splits with features and optional augmentation."""
    with open(data_config) as f:
        d_cfg = yaml.safe_load(f)
    with open(train_config) as f:
        t_cfg = yaml.safe_load(f)

    set_global_seed(t_cfg.get("seed", 42))
    out_dir = Path(d_cfg.get("streaming", {}).get("output_dir", "data/processed"))
    feats_path = out_dir / "features.parquet"
    windows_path = out_dir / "windows.npy"

    # ---- 1. Stream waveforms (or reuse a previous run) --------------------
    if reuse_features and feats_path.exists():
        click.echo(f"[build] Reusing {feats_path}")
        feats = pd.read_parquet(feats_path)
        windows = np.load(windows_path)
    else:
        cat = pd.read_parquet(catalog)
        click.echo(f"[build] Catalog: {len(cat)} events")

        if region_box:
            lo_a, hi_a, lo_o, hi_o = (float(x) for x in region_box.split(","))
            cat = cat[
                cat.latitude.between(lo_a, hi_a) & cat.longitude.between(lo_o, hi_o)
            ].reset_index(drop=True)
            click.echo(f"[build] Region filter -> {len(cat)} events")

        streamer = WaveformStreamer(d_cfg)

        # Drop events with no station in range before spending the budget on them.
        before = len(cat)
        cat = streamer.prefilter_by_station_coverage(cat)
        click.echo(f"[build] Station coverage filter: {before} -> {len(cat)} events")
        if cat.empty:
            click.echo("[build] No events have station coverage — nothing to stream.")
            return

        if balance:
            cat = _balance_classes(cat, max_events)
            click.echo(
                f"[build] Balanced selection: {len(cat)} events "
                f"({int((cat.class_label == 'explosion').sum())} explosions)"
            )

        result = streamer.run(cat, max_events=None if balance else max_events)
        click.echo(
            f"[build] Streamed {result.n_traces_kept} traces from "
            f"{result.n_events_attempted} events "
            f"({result.n_failed} events yielded nothing); "
            f"peak scratch {result.peak_cache_mb:.0f} MB"
        )
        if result.n_traces_kept == 0:
            click.echo("[build] No traces retrieved — nothing to split.")
            return
        feats = pd.read_parquet(result.features_path)
        windows = np.load(result.windows_path)

    click.echo(
        f"[build] Features: {len(feats)} traces / {feats.event_id.nunique()} events "
        f"({int((feats.class_label == 'explosion').sum())} explosion traces)"
    )

    if mixed_stations_only:
        per_station = feats.groupby("station")["class_label"].nunique()
        mixed = set(per_station[per_station > 1].index)
        kept = feats[feats["station"].isin(mixed)]
        click.echo(
            f"[build] Mixed-station filter: {len(feats)} -> {len(kept)} traces "
            f"({len(mixed)}/{len(per_station)} stations saw both classes)"
        )
        if kept.empty:
            click.echo(
                "[build] No station recorded both classes — the split would measure "
                "station identity, not physics. Stream more events before training."
            )
            return
        feats = kept.reset_index(drop=True)

    # ---- 2. Windows stay out of the split files ---------------------------
    # Each split keeps only `window_index` into windows.npy. Embedding the
    # arrays instead would (a) fail outright, since Parquet cannot store a 2-D
    # array per row, and (b) write the waveform data three times over. The
    # trainer rehydrates them via the index.
    if "window_index" not in feats.columns:
        raise click.ClickException("features.parquet has no window_index column")
    n_windows = len(windows)
    feats = feats[feats["window_index"] < n_windows].reset_index(drop=True)

    # ---- 3. Training-only synthetic augmentation --------------------------
    if no_augment:
        t_cfg.setdefault("augmentation", {})["enabled"] = False
        click.echo("[build] Augmentation disabled (ablation mode).")

    # ---- 4. Both split variants -------------------------------------------
    # K-means needs fewer clusters than events. The configured value is tuned
    # for a full-scale run; a small MVP pool would otherwise produce empty or
    # single-event blocks.
    n_events = feats["event_id"].nunique()
    configured = t_cfg["splits"].get("n_geo_clusters", 10)
    n_clusters = max(3, min(configured, n_events // 5))
    if n_clusters != configured:
        t_cfg["splits"]["n_geo_clusters"] = n_clusters
        click.echo(f"[build] geo clusters {configured} -> {n_clusters} for {n_events} events")

    splitter = DatasetSplitter(t_cfg)
    for variant, maker in (
        ("random", splitter.make_random_split),
        ("geo_blocked", splitter.make_geo_blocked_split),
    ):
        try:
            splits = maker(feats)
        except ValueError as exc:
            click.echo(f"[build] {variant} split skipped: {exc}")
            continue
        sizes = {k: len(v) for k, v in splits.items()}
        click.echo(f"[build] {variant:12} -> {sizes}")

    click.echo(f"[build] Splits written under {t_cfg['splits']['output_dir']}")


def _balance_classes(cat: pd.DataFrame, max_events: int | None) -> pd.DataFrame:
    """Take all explosions, then an equal number of earthquakes.

    Explosions are the scarce class and the whole point of the task. Streaming a
    raw head() of a global catalog would spend almost the entire budget on
    earthquakes, so the sample is balanced at selection time rather than after.
    """
    exp = cat[cat["class_label"] == "explosion"]
    eq = cat[cat["class_label"] == "earthquake"]

    n_exp = len(exp) if max_events is None else min(len(exp), max_events // 2)
    n_eq = n_exp if max_events is None else max_events - n_exp

    exp_s = exp.sample(n=min(n_exp, len(exp)), random_state=42)
    eq_s = eq.sample(n=min(n_eq, len(eq)), random_state=42)
    return (
        pd.concat([exp_s, eq_s], ignore_index=True)
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    main()
