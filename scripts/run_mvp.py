"""CLI: End-to-end MVP — train both models, predict, and score both split variants.

This closes the last gap in the pipeline. ``train.py`` fits models and
``evaluate.py`` draws performance surfaces, but nothing connected them: the
surface needs ``pred_prob`` and ``pred_magnitude`` columns that only a fitted
model can supply.

For each split variant (random and geographically blocked) this:

1. fits the GBT baseline on physics discriminants alone,
2. fits the multi-task CNN on waveform + physics,
3. writes both models' predictions back onto the test set,
4. reports classification and magnitude metrics side by side.

Reporting both variants together is the point. The random split says how well the
model generalises to new events; the geo-blocked split says whether it merely
learned which stations and regions produce blasts. The gap between them is the
headline result, so it is printed explicitly rather than buried.
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, recall_score

from seismoforensics.models.multitask_model import SeismoForensicsModel
from seismoforensics.training.train import PHYSICS_FEATURE_COLS, train_deep_model
from seismoforensics.utils.logging import get_logger
from seismoforensics.utils.seed import set_global_seed

log = get_logger(__name__)

SPLIT_VARIANTS = ("random", "geo_blocked")


def _load_split(split_dir: Path, name: str, windows: np.ndarray | None) -> pd.DataFrame:
    """Load a split and rehydrate its waveform windows from ``windows.npy``.

    Splits store only ``window_index``; the arrays live once in the window store.
    Rehydrating here matters: ``train.py`` silently substitutes zero tensors when
    the ``waveform`` column is absent, so a missing attach would train the CNN on
    nothing at all and still report a score.
    """
    df = pd.read_parquet(split_dir / f"{name}.parquet")
    if windows is not None and "window_index" in df.columns:
        idx = df["window_index"].to_numpy()
        valid = (idx >= 0) & (idx < len(windows))
        if not valid.all():
            df = df[valid].reset_index(drop=True)
            idx = df["window_index"].to_numpy()
        df["waveform"] = [windows[i].astype(np.float32)[None, :] for i in idx]
    return df


def _phys(df: pd.DataFrame) -> np.ndarray:
    cols = [c for c in PHYSICS_FEATURE_COLS if c in df.columns]
    return df[cols].fillna(0.0).to_numpy(dtype=np.float32)


def _labels(df: pd.DataFrame) -> np.ndarray:
    return (df["class_label"] == "explosion").to_numpy().astype(int)


def _stack_waveforms(df: pd.DataFrame, n_samples: int) -> np.ndarray:
    """Stack the stored model-input windows into ``[n, 1, n_samples]``."""
    if "waveform" not in df.columns:
        return np.zeros((len(df), 1, n_samples), dtype=np.float32)
    arrs = []
    for w in df["waveform"]:
        a = np.asarray(w, dtype=np.float32).reshape(-1)
        if a.size < n_samples:
            a = np.pad(a, (0, n_samples - a.size))
        arrs.append(a[:n_samples])
    return np.stack(arrs)[:, None, :]


def _fit_baseline(
    train: pd.DataFrame, test: pd.DataFrame, m_cfg: dict, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """GBT on physics features only — the deliberately simple reference point."""
    p = m_cfg.get("baseline", {})
    clf = GradientBoostingClassifier(
        n_estimators=p.get("n_estimators", 200),
        max_depth=p.get("max_depth", 5),
        learning_rate=p.get("learning_rate", 0.05),
        subsample=p.get("subsample", 0.8),
        random_state=seed,
    )
    clf.fit(_phys(train), _labels(train))
    prob = clf.predict_proba(_phys(test))[:, 1]

    reg = GradientBoostingRegressor(
        n_estimators=p.get("n_estimators", 200),
        max_depth=p.get("max_depth", 5),
        learning_rate=p.get("learning_rate", 0.05),
        random_state=seed,
    )
    reg.fit(_phys(train), train["magnitude"].to_numpy(dtype=float))
    mag = reg.predict(_phys(test))
    return prob, mag


def _predict_deep(
    model: SeismoForensicsModel, test: pd.DataFrame, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:
    """Predict on the test split, matching the model's device and dtype.

    Training may leave the model on MPS or CUDA while these tensors are built on
    CPU, and the stored windows are float16. Both mismatches raise at the first
    convolution, so device and dtype are pinned to the model's own parameters.
    """
    model.eval()
    device = next(model.parameters()).device
    x = torch.from_numpy(
        np.ascontiguousarray(_stack_waveforms(test, n_samples), dtype=np.float32)
    ).to(device)
    ph = torch.from_numpy(np.ascontiguousarray(_phys(test), dtype=np.float32)).to(device)
    with torch.no_grad():
        logits, mag, _ = model(x, physics_features=ph)
    return (
        torch.sigmoid(logits).squeeze(-1).detach().cpu().numpy(),
        mag.squeeze(-1).detach().cpu().numpy(),
    )


def _score(y: np.ndarray, prob: np.ndarray, mag_true: np.ndarray, mag_pred: np.ndarray) -> dict:
    pred = (prob >= 0.5).astype(int)
    ok = np.isfinite(mag_true) & np.isfinite(mag_pred)
    return {
        "n": int(len(y)),
        "n_explosion": int(y.sum()),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "accuracy": float((pred == y).mean()),
        "mae_magnitude": (
            float(mean_absolute_error(mag_true[ok], mag_pred[ok])) if ok.any() else float("nan")
        ),
    }


@click.command()
@click.option("--data-config", "-d", default="configs/data.yaml", show_default=True)
@click.option("--model-config", "-m", default="configs/model.yaml", show_default=True)
@click.option("--train-config", "-t", default="configs/train.yaml", show_default=True)
@click.option(
    "--epochs", default=None, type=int, help="Override training epochs (MVP: keep small)."
)
@click.option("--skip-deep", is_flag=True, default=False, help="Baseline only.")
@click.option("--output", "-o", default="reports/mvp_results.json", show_default=True)
def main(
    data_config: str,
    model_config: str,
    train_config: str,
    epochs: int | None,
    skip_deep: bool,
    output: str,
) -> None:
    """Run the full MVP: train, predict, score, and write test sets with predictions."""
    with open(model_config) as f:
        m_cfg = yaml.safe_load(f)
    with open(train_config) as f:
        t_cfg = yaml.safe_load(f)
    with open(data_config) as f:
        d_cfg = yaml.safe_load(f)
    seed = t_cfg.get("seed", 42)
    set_global_seed(seed)
    if epochs:
        t_cfg.setdefault("training", {})["num_epochs"] = epochs

    n_samples = int(
        m_cfg["backbone"].get("window_s", 60.0)
        * d_cfg["preprocessing"].get("target_sample_rate", 50.0)
    )
    splits_root = Path(t_cfg["splits"]["output_dir"])
    win_path = Path(d_cfg.get("streaming", {}).get("output_dir", "data/processed")) / "windows.npy"
    windows = np.load(win_path) if win_path.exists() else None
    if windows is None:
        click.echo(f"[mvp] WARNING: {win_path} missing — the CNN would see zeros; baseline only")
        skip_deep = True
    else:
        click.echo(f"[mvp] Window store: {windows.shape} {windows.dtype}")
    results: dict[str, dict] = {}

    for variant in SPLIT_VARIANTS:
        split_dir = splits_root / variant
        if not (split_dir / "test.parquet").exists():
            click.echo(f"[mvp] {variant}: no splits found, skipping")
            continue

        train = _load_split(split_dir, "train", windows)
        val = _load_split(split_dir, "val", windows)
        test = _load_split(split_dir, "test", windows)
        click.echo(f"\n[mvp] === {variant} ===  train={len(train)} val={len(val)} test={len(test)}")

        y = _labels(test)
        mag_true = test["magnitude"].to_numpy(dtype=float)
        variant_res: dict[str, dict] = {}

        # --- GBT baseline: physics features only ---------------------------
        if len(np.unique(_labels(train))) < 2:
            click.echo("[mvp] train split has a single class — skipping baseline")
        else:
            prob_b, mag_b = _fit_baseline(train, test, m_cfg, seed)
            variant_res["baseline_gbt"] = _score(y, prob_b, mag_true, mag_b)
            click.echo(f"[mvp] baseline GBT : {variant_res['baseline_gbt']}")
            test["pred_prob"] = prob_b
            test["pred_magnitude"] = mag_b

        # --- Multi-task CNN ------------------------------------------------
        if not skip_deep:
            try:
                model = train_deep_model(train, val, m_cfg, t_cfg, run_name=f"mvp_{variant}")
                prob_d, mag_d = _predict_deep(model, test, n_samples)
                variant_res["deep_cnn"] = _score(y, prob_d, mag_true, mag_d)
                click.echo(f"[mvp] deep CNN    : {variant_res['deep_cnn']}")
                test["pred_prob"] = prob_d
                test["pred_magnitude"] = mag_d
            except Exception as exc:
                click.echo(f"[mvp] deep model failed: {type(exc).__name__}: {exc}")
                log.warning("deep_model_failed", variant=variant, error=str(exc))

        # Predictions go back onto the test set so evaluate.py can draw surfaces.
        keep = [c for c in test.columns if c != "waveform"]
        test[keep].to_parquet(split_dir / "test.parquet", index=False)
        results[variant] = variant_res

    # --- The comparison that matters ---------------------------------------
    if "random" in results and "geo_blocked" in results:
        click.echo("\n[mvp] === random vs geo-blocked (shortcut-learning check) ===")
        for model_name in ("baseline_gbt", "deep_cnn"):
            r = results["random"].get(model_name)
            g = results["geo_blocked"].get(model_name)
            if r and g:
                click.echo(
                    f"  {model_name:12} F1 {r['f1']:.3f} -> {g['f1']:.3f} "
                    f"(drop {r['f1'] - g['f1']:+.3f}) | "
                    f"MAE {r['mae_magnitude']:.3f} -> {g['mae_magnitude']:.3f}"
                )

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    click.echo(f"\n[mvp] Results -> {out}")


if __name__ == "__main__":
    main()
