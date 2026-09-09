"""CLI: Train the multi-task model or the GBT baseline."""

from __future__ import annotations

import click
import pandas as pd
import yaml

from seismoforensics.utils.logging import get_logger
from seismoforensics.utils.seed import set_global_seed

log = get_logger(__name__)


@click.command()
@click.option("--model-config", "-m", default="configs/model.yaml", show_default=True)
@click.option("--train-config", "-t", default="configs/train.yaml", show_default=True)
@click.option("--split-dir", "-s", default="data/processed/splits/random", show_default=True,
              help="Directory containing train.parquet, val.parquet, test.parquet.")
@click.option("--model", default="deep", type=click.Choice(["deep", "baseline"]),
              show_default=True, help="'deep' = CNN multi-task; 'baseline' = GBT on physics features.")
@click.option("--run-name", "-r", default=None, help="Optional MLflow run name.")
def main(
    model_config: str,
    train_config: str,
    split_dir: str,
    model: str,
    run_name: str | None,
) -> None:
    """Train the seismoforensics model."""
    with open(model_config) as f:
        m_cfg = yaml.safe_load(f)
    with open(train_config) as f:
        t_cfg = yaml.safe_load(f)

    set_global_seed(t_cfg.get("seed", 42))

    train_df = pd.read_parquet(f"{split_dir}/train.parquet")
    val_df = pd.read_parquet(f"{split_dir}/val.parquet")
    click.echo(f"[seismoforensics] Train: {len(train_df)} rows | Val: {len(val_df)} rows")

    if model == "deep":
        from seismoforensics.training.train import train_deep_model  # noqa: PLC0415
        trained = train_deep_model(train_df, val_df, m_cfg, t_cfg, run_name=run_name)
        click.echo("[seismoforensics] Deep model training complete.")
    else:
        from seismoforensics.training.train import train_baseline  # noqa: PLC0415
        trained = train_baseline(train_df, val_df, m_cfg, t_cfg)
        click.echo("[seismoforensics] GBT baseline training complete.")


if __name__ == "__main__":
    main()
