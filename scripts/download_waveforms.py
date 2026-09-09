"""CLI: Download waveforms from EarthScope for catalog events."""

from __future__ import annotations

import click
import pandas as pd
import yaml

from seismoforensics.data.waveforms import WaveformFetcher
from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)


@click.command()
@click.option("--config", "-c", default="configs/data.yaml", show_default=True)
@click.option("--catalog", "-k", required=True,
              help="Path to catalog Parquet file (from download_catalog.py).")
@click.option("--limit", "-n", default=None, type=int,
              help="Limit to first N events (for testing).")
def main(config: str, catalog: str, limit: int | None) -> None:
    """Retrieve raw waveforms from EarthScope for each catalog event."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    df = pd.read_parquet(catalog)
    if limit:
        df = df.head(limit)
        click.echo(f"[seismoforensics] Processing first {limit} events.")

    fetcher = WaveformFetcher(cfg["waveforms"])
    log_df = fetcher.fetch_all(df)

    n_ok = int(log_df["status"].isin(["success", "skipped_cached"]).sum())
    n_fail = int(log_df["status"].isin(["no_data", "error"]).sum())
    click.echo(
        f"[seismoforensics] Waveforms: {n_ok} retrieved, {n_fail} failed "
        f"(drop rate: {n_fail / max(len(log_df), 1):.1%})"
    )


if __name__ == "__main__":
    main()
