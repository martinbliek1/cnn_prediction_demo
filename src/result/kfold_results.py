#!/usr/bin/env python3

"""Aggregates the folds' fold_results.json into kfold_results.json."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------------------
# Paths and Metrics
# --------------------------------------------------------------------------------------
SUPPORTED_METRICS = ["R2", "MAE", "MSE", "RMSE"]
TIMING_KEYS = [
    "data_loading_seconds",
    "training_seconds",
    "total_seconds",
    "seconds_per_epoch",
]
OUTPUT_FILENAME = "kfold_results.json"


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------
def load_valid_folds(kfold_dir: Path) -> list[dict[str, Any]]:
    """Loads the fold_results.json of every fold directory that has one."""
    fold_data = []
    for fold_dir in sorted(kfold_dir.glob("fold_*")):
        json_path = fold_dir / "fold_results.json"
        if fold_dir.is_dir() and json_path.exists():
            fold_data.append(json.loads(json_path.read_text()))
    return fold_data


def mean_std(
    folds_data: list[dict[str, Any]], section: str, key: str
) -> dict[str, float] | None:
    """Returns the mean and std over the folds that report section[key]."""
    vals = [
        f.get(section, {}).get(key)
        for f in folds_data
        if f.get(section, {}).get(key) is not None
    ]
    if not vals:
        return None
    return {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals))}


def aggregate_timing(folds_data: list[dict[str, Any]]) -> dict[str, Any]:
    """Returns the mean and std over folds of each timing value."""
    timing_stats = {}
    for key in TIMING_KEYS:
        stats = mean_std(folds_data, "timing", key)
        if stats:
            timing_stats[key] = stats
    return timing_stats


def aggregate_metrics(
    folds_data: list[dict[str, Any]], section: str, metric: str
) -> dict[str, Any]:
    """Returns the train and val mean and std over folds of one metric."""
    metric_stats = {}
    for split in ["train", "val"]:
        stats = mean_std(folds_data, section, f"{metric}_{split}")
        if stats:
            metric_stats[split] = stats
    return metric_stats


def aggregate_primary_epoch(folds_data: list[dict[str, Any]]) -> dict[str, Any]:
    """Returns the mean and std over folds of the metrics at the primary best epoch."""
    primary_metric = (
        folds_data[0]
        .get("evaluation_primary_epoch", {})
        .get("primary_metric", "Unknown")
    )
    stats = {"primary_metric": primary_metric, "metrics": {}}

    for metric in SUPPORTED_METRICS:
        metric_stats = aggregate_metrics(folds_data, "evaluation_primary_epoch", metric)
        if metric_stats:
            stats["metrics"][metric] = metric_stats

    return stats


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def process_kfold_directory(kfold_dir: Path, overwrite: bool) -> None:
    """Aggregates one experiment folder and writes kfold_results.json."""
    out_path = kfold_dir / OUTPUT_FILENAME

    if out_path.exists() and not overwrite:
        print(
            f"Skipping {kfold_dir.name} - {OUTPUT_FILENAME} exists. Use --overwrite to "
            "bypass."
        )
        return

    folds_data = load_valid_folds(kfold_dir)
    if not folds_data:
        print(f"Skipping {kfold_dir.name} - No valid fold_results.json files found.")
        return
    n_folds = len(json.loads((kfold_dir / "fold_splits.json").read_text()))
    if len(folds_data) != n_folds:
        raise ValueError(
            f"{kfold_dir}: {len(folds_data)} of {n_folds} folds have a "
            "fold_results.json; a mean over part of the folds is not a K-fold result"
        )

    hparams = folds_data[0].get("hyperparameters", {})

    kfold_results = {
        "timestamp": datetime.now().isoformat(),
        "n_folds_processed": len(folds_data),
        "hyperparameters": hparams,
        "timing": aggregate_timing(folds_data),
        "evaluation_primary_epoch": aggregate_primary_epoch(folds_data),
    }

    with out_path.open("w") as f:
        json.dump(kfold_results, f, indent=2)

    print(f"  result  {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregates the fold results of a K-fold experiment"
    )
    parser.add_argument(
        "--experiment_dir", type=str, required=True, help="Experiment folder"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=f"Replace an existing {OUTPUT_FILENAME}",
    )
    args = parser.parse_args()

    experiment_dir = Path(args.experiment_dir)
    if not experiment_dir.exists():
        raise FileNotFoundError(f"Directory not found: {experiment_dir}")
    process_kfold_directory(experiment_dir, args.overwrite)


if __name__ == "__main__":
    main()
