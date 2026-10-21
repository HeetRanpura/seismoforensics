"""CLI: Assemble the labeled event catalog.

Combines Tier-1 curated datasets (SeisBench, e.g. PNW — the explosion-label
anchor) with Tier-2 FDSN event catalogs (USGS ComCat, ISC, IASPEI GT), then
de-duplicates the same physical event across sources into one canonical row.

Backward compatible: with the stock single-provider config and curated loading
disabled, this behaves exactly like the original USGS-only pull.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import click
import pandas as pd
import yaml

from seismoforensics.data.catalog import MultiCatalogFetcher
from seismoforensics.data.curated import SeisBenchLoader
from seismoforensics.data.merge import merge_catalogs
from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)


@click.command()
@click.option(
    "--config",
    "-c",
    default="configs/data.yaml",
    show_default=True,
    help="Path to data config YAML.",
)
@click.option("--output-dir", "-o", default=None, help="Override catalog output directory.")
@click.option(
    "--no-merge",
    is_flag=True,
    default=False,
    help="Skip cross-source de-duplication (keep every source row).",
)
def main(config: str, output_dir: str | None, no_merge: bool) -> None:
    """Fetch, combine, and de-duplicate the seismic event catalog."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    catalog_cfg = cfg["catalog"]
    out_dir = Path(output_dir or catalog_cfg.get("output_dir", "data/catalogs"))

    frames: list[pd.DataFrame] = []

    # Tier 1 — curated ML-ready datasets (waveform + label bundled).
    curated_cfg = cfg.get("curated_datasets", {})
    curated_df = SeisBenchLoader(curated_cfg).load()
    if not curated_df.empty:
        frames.append(curated_df)
        click.echo(f"[seismoforensics] Curated: {len(curated_df)} events")

    # Tier 2 — FDSN event catalogs (multi-provider, multi-region).
    fdsn_df = MultiCatalogFetcher(catalog_cfg).fetch()
    if not fdsn_df.empty:
        frames.append(fdsn_df)
        click.echo(f"[seismoforensics] FDSN catalogs: {len(fdsn_df)} events")

    if not frames:
        log.warning("catalog_empty_nothing_saved")
        return

    combined = pd.concat(frames, ignore_index=True)
    df = combined if no_merge else merge_catalogs(combined)

    n_exp = int((df["class_label"] == "explosion").sum())
    click.echo(
        f"[seismoforensics] Unified catalog: {len(df)} events "
        f"({n_exp} explosions) from sources {sorted(df['source'].unique())}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pull_date = datetime.now(tz=UTC).date().isoformat()
    out_path = out_dir / f"catalog_{pull_date}_unified.parquet"
    df.to_parquet(out_path, index=False)
    log.info("unified_catalog_saved", path=str(out_path), n_rows=len(df), n_explosions=n_exp)
    click.echo(f"[seismoforensics] Catalog saved → {out_path}")


if __name__ == "__main__":
    main()
