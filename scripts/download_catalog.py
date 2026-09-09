"""CLI: Download event catalog from USGS ComCat."""

from __future__ import annotations

from pathlib import Path

import click
import yaml

from seismoforensics.data.catalog import CatalogFetcher
from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)


@click.command()
@click.option("--config", "-c", default="configs/data.yaml", show_default=True,
              help="Path to data config YAML.")
@click.option("--output-dir", "-o", default=None,
              help="Override catalog output directory.")
def main(config: str, output_dir: str | None) -> None:
    """Fetch and cache the seismic event catalog from USGS ComCat."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    catalog_cfg = cfg["catalog"]
    if output_dir:
        catalog_cfg["output_dir"] = output_dir

    fetcher = CatalogFetcher(catalog_cfg)
    df = fetcher.fetch()

    if df.empty:
        log.warning("catalog_empty_nothing_saved")
        return

    out_path = fetcher.save(df, catalog_cfg.get("output_dir", "data/catalogs"))
    click.echo(f"[seismoforensics] Catalog saved → {out_path}  ({len(df)} events)")


if __name__ == "__main__":
    main()
