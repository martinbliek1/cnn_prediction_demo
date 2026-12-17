#!/usr/bin/env python3

"""Extracts per-fold metrics from the training logs into fold_N/fold_results.json.

Runs on one experiment folder (--experiment_dir, optionally --fold). Called by
train_single_fold.py after each fold.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Paths and Metrics
# --------------------------------------------------------------------------------------
SUPPORTED_METRICS = ["R2", "MAE", "MSE", "RMSE"]
# Training saves best.ckpt at the epoch of lowest val MAE, so the reported epoch is the
# one of the saved model
BEST_EPOCH_METRIC = "MAE"

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def extract_timing_data(log_file: Path, epochs: int) -> dict[str, float]:
    """Parses timing metrics from a fold's train_log.txt."""
    content = log_file.read_text()
    patterns = {
        "data_loading_seconds": r"data_load=([\d.]+)s",
        "training_seconds": r"train=([\d.]+)s",
        "total_seconds": r"total=([\d.]+)s",
    }

    timing_data = {}
    # The log is appended to on a rerun, so the last match is the current run
    for key, pattern in patterns.items():
        matches = re.findall(pattern, content)
        if matches:
            timing_data[key] = float(matches[-1])

    if "training_seconds" in timing_data and epochs > 0:
        timing_data["seconds_per_epoch"] = timing_data["training_seconds"] / epochs

    return timing_data


def extract_metric_stats(
    df: pd.DataFrame, metric_name: str, target_epoch: int | None = None
) -> dict[str, Any] | None:
    """Returns a metric's best epoch and values, or its values at target_epoch."""
    train_col = f"train_{metric_name}"
    val_col = f"val_{metric_name}"

    if train_col not in df.columns or val_col not in df.columns:
        return None

    df_grouped = df.groupby("epoch")[[train_col, val_col]].last()

    val_valid = df_grouped[df_grouped[val_col].notna()]
    if val_valid.empty:
        return None

    train_valid = df_grouped[df_grouped[train_col].notna()]
    if train_valid.empty:
        return None

    epochs_val = val_valid.index.values
    val_vals = val_valid[val_col].values

    df_aligned = df_grouped.copy()
    df_aligned[train_col] = df_aligned[train_col].ffill()
    train_vals_aligned = df_aligned.loc[epochs_val, train_col].values

    if target_epoch is not None:
        if target_epoch not in epochs_val:
            return None
        best_idx = np.where(epochs_val == target_epoch)[0][0]
    else:
        best_idx = np.nanargmin(val_vals)

    best_epoch = int(epochs_val[best_idx])
    best_val = float(val_vals[best_idx])
    best_train = float(train_vals_aligned[best_idx])

    return {"best_epoch": best_epoch, "val_value": best_val, "train_value": best_train}


def process_fold_directory(
    fold_dir: Path,
    fold_num: int,
    gas: str,
    gridsize: int,
    hparams: dict[str, Any],
    overwrite: bool,
) -> None:
    """Extracts one fold's metrics and writes them to fold_results.json."""
    output_path = fold_dir / "fold_results.json"

    if output_path.exists() and not overwrite:
        print(
            f"Skipping {fold_dir.name} - fold_results.json exists. Use --overwrite to "
            "bypass."
        )
        return

    metrics_csv = fold_dir / "metrics.csv"
    if not metrics_csv.exists():
        print(f"Skipping {fold_dir.name} - No metrics.csv found.")
        return

    df = pd.read_csv(metrics_csv)
    best_ckpt_path = fold_dir / "checkpoints" / "best.ckpt"

    log_file = fold_dir / "train_log.txt"
    timing_data = {}
    if log_file.exists():
        timing_data = extract_timing_data(log_file, hparams["epochs"])
    else:
        print(
            f"WARNING: no train_log.txt in {fold_dir}, timing left out", file=sys.stderr
        )

    fold_results = {
        "fold_number": fold_num,
        "timestamp": pd.Timestamp.now().isoformat(),
        "hyperparameters": {"gas": gas, "gridsize": gridsize, **hparams},
        # Relative to the experiment folder, so the file stays valid when it moves
        "best_model_path": (
            str(best_ckpt_path.relative_to(fold_dir.parent))
            if best_ckpt_path.exists()
            else None
        ),
        "timing": timing_data,
        "evaluation_primary_epoch": {
            "primary_metric": BEST_EPOCH_METRIC,
            "target_epoch": None,
        },
    }

    best = extract_metric_stats(df, BEST_EPOCH_METRIC)
    primary_best_epoch = best["best_epoch"] if best else None

    # Every metric at that epoch: the values reported
    if primary_best_epoch is not None:
        fold_results["evaluation_primary_epoch"]["target_epoch"] = primary_best_epoch
        for metric_name in SUPPORTED_METRICS:
            stats_at_primary = extract_metric_stats(
                df, metric_name, target_epoch=primary_best_epoch
            )
            if stats_at_primary:
                fold_results["evaluation_primary_epoch"][f"{metric_name}_train"] = (
                    stats_at_primary["train_value"]
                )
                fold_results["evaluation_primary_epoch"][f"{metric_name}_val"] = (
                    stats_at_primary["val_value"]
                )

    with output_path.open("w") as f:
        json.dump(fold_results, f, indent=2)

    print(
        f"Processed: {gas} | Grid {gridsize} | {fold_dir.parent.name} | Fold {fold_num}"
    )


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extracts per-fold metrics from the training logs"
    )
    parser.add_argument(
        "--experiment_dir", type=str, required=True, help="Experiment folder"
    )
    parser.add_argument(
        "--fold", type=int, help="Only this fold (default: every fold of the folder)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing fold_results.json"
    )
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir)
    config = json.loads((experiment_dir / "experiment_config.json").read_text())
    settings = config["hyperparameters"]
    gas = settings["gas"]
    gridsize = int(settings["gridsize"])
    hparams = {
        "learning_rate": settings["learning_rate"],
        "dropout": settings["dropout"],
        "batch_size": settings["batch_size"],
        "epochs": settings["epochs"],
        "kfold": config["kfold_config"]["n_splits"],
        "architecture": config["architecture"],
        "descriptor_type": settings["descriptor_type"],
        "injection_point": settings["injection_point"],
    }

    if args.fold:
        fold_dirs = [experiment_dir / f"fold_{args.fold}"]
        if not fold_dirs[0].is_dir():
            raise FileNotFoundError(f"Fold directory not found: {fold_dirs[0]}")
    else:
        fold_dirs = sorted(d for d in experiment_dir.glob("fold_*") if d.is_dir())
    for fold_dir in fold_dirs:
        process_fold_directory(
            fold_dir,
            int(fold_dir.name.split("_")[1]),
            gas,
            gridsize,
            hparams,
            args.overwrite,
        )


if __name__ == "__main__":
    main()
