"""CLI: Preprocess waveforms, extract features, augment, and split dataset."""

from __future__ import annotations

import click
import pandas as pd
import yaml

from seismoforensics.utils.logging import get_logger

log = get_logger(__name__)


@click.command()
@click.option("--data-config", "-d", default="configs/data.yaml", show_default=True)
@click.option("--train-config", "-t", default="configs/train.yaml", show_default=True)
@click.option("--catalog", "-k", required=True,
              help="Path to catalog Parquet file.")
@click.option("--waveform-log", "-w", required=True,
              help="Path to retrieval_log.csv from download_waveforms.py.")
@click.option("--no-augment", is_flag=True, default=False,
              help="Skip synthetic augmentation (for ablation runs).")
def main(
    data_config: str,
    train_config: str,
    catalog: str,
    waveform_log: str,
    no_augment: bool,
) -> None:
    """Build train/val/test splits with features and optional augmentation."""
    with open(data_config) as f:
        d_cfg = yaml.safe_load(f)
    with open(train_config) as f:
        t_cfg = yaml.safe_load(f)

    if no_augment:
        t_cfg["augmentation"]["enabled"] = False
        click.echo("[seismoforensics] Augmentation disabled (ablation mode).")

    click.echo("[seismoforensics] build_dataset stub — integrate preprocessing → features → splits")
    click.echo("  This script orchestrates: Preprocessor → DiscriminantExtractor → WaveformAugmentor → DatasetSplitter")
    click.echo("  Full waveform loading pipeline to be wired in Stage 6 execution.")
    log.info("build_dataset_invoked", catalog=catalog, waveform_log=waveform_log)


if __name__ == "__main__":
    main()
