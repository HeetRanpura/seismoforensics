"""CLI: Evaluate a trained model and generate performance surfaces."""

from __future__ import annotations

import click
import pandas as pd
import yaml

from seismoforensics.evaluation.performance_surface import PerformanceSurface
from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)


@click.command()
@click.option("--train-config", "-t", default="configs/train.yaml", show_default=True)
@click.option("--random-test", "-r", default="data/processed/splits/random/test.parquet",
              show_default=True, help="Test parquet from the random split.")
@click.option("--geo-test", "-g", default="data/processed/splits/geo_blocked/test.parquet",
              show_default=True, help="Test parquet from the geo-blocked split.")
@click.option("--output-dir", "-o", default="reports/figures", show_default=True)
def main(
    train_config: str,
    random_test: str,
    geo_test: str,
    output_dir: str,
) -> None:
    """Generate performance surface heatmaps for both split variants."""
    with open(train_config) as f:
        t_cfg = yaml.safe_load(f)

    surface = PerformanceSurface(t_cfg["evaluation"])

    random_df = pd.read_parquet(random_test)
    geo_df = pd.read_parquet(geo_test)

    click.echo(f"[seismoforensics] Random test: {len(random_df)} rows")
    click.echo(f"[seismoforensics] Geo-blocked test: {len(geo_df)} rows")

    surface.plot_and_save(random_df, split_variant="random", output_dir=output_dir)
    surface.plot_and_save(geo_df, split_variant="geo_blocked", output_dir=output_dir)
    surface.compare_splits(random_df, geo_df, output_dir=output_dir)

    click.echo(f"[seismoforensics] Figures saved → {output_dir}/")


if __name__ == "__main__":
    main()
