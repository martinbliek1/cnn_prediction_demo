"""Out-of-fold predictions of a trained K-fold experiment.

Each structure is predicted by the model of the fold where it was in the validation set,
with the same preprocessing as in training. Writes prediction/predictions_oof.csv and
prediction/metrics_oof.json in the experiment folder.
"""

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader
from tqdm import tqdm

# --------------------------------------------------------------------------------------
# Path Setup
# --------------------------------------------------------------------------------------

# Before importing model.registry and my_utils
SCRIPTS_PATH = Path(__file__).resolve().parent.parent
sys.path.append(str(SCRIPTS_PATH))

from descriptor_sets import descriptor_csv_path
from model.registry import get_architecture_info, get_model_class
from my_utils import (
    NORMALIZATION_STATS,
    load_descriptor_table,
    load_normalization_stats,
    load_target_log10,
    scale_descriptors,
)

# --------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Out-of-Fold (OOF) Inference for K-Fold Models"
)
parser.add_argument(
    "--experiment_dir",
    type=str,
    required=True,
    help="Experiment folder; its experiment_config.json gives the architecture, gas, "
    "grid size and descriptor set",
)
parser.add_argument(
    "--batch_size", type=int, default=32, help="Batch size (default 32)"
)
parser.add_argument(
    "--num_workers",
    type=int,
    default=4,
    help="DataLoader worker processes (default: 4)",
)
parser.add_argument(
    "--overwrite", action="store_true", help="Replace existing predictions"
)
parser.add_argument(
    "--verbose",
    action="store_true",
    help="Print every step and a progress bar per fold",
)

args = parser.parse_args()


def log(*parts: Any) -> None:
    """Prints progress details, only with --verbose."""
    if args.verbose:
        print(*parts)


def fail(message: str) -> None:
    """Prints an error to stderr and stops the script."""
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------------------
# Experiment Settings
# --------------------------------------------------------------------------------------

experiment_dir = Path(args.experiment_dir)
with (experiment_dir / "experiment_config.json").open() as f:
    exp_config = json.load(f)
hparams = exp_config["hyperparameters"]

architecture = exp_config["architecture"]
gas = hparams["gas"]
grid_size = int(hparams["gridsize"])
descriptor_type = hparams["descriptor_type"]
injection_point = hparams["injection_point"]
arch_info = get_architecture_info(architecture)

# --------------------------------------------------------------------------------------
# Experiment Paths
# --------------------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = SCRIPTS_PATH.parent / "data"
RAW_DIR = DATA_DIR / "voxel" / gas / str(grid_size) / "raw"

# Targets always from the diffusion coefficient CSV; fusion models also read a
# descriptor CSV.
CSV_PATH = DATA_DIR / "dcoeff" / f"data_diffusion_{gas}.csv"
DESCRIPTOR_CSV = (
    descriptor_csv_path(DATA_DIR, descriptor_type, gas)
    if arch_info.needs_descriptors
    else None
)

SPLITS_JSON = experiment_dir / "fold_splits.json"
OUTPUT_DIR = experiment_dir / "prediction"

# --------------------------------------------------------------------------------------
# Data Preparation
# --------------------------------------------------------------------------------------


class LazyVoxelsDataset(torch.utils.data.Dataset):
    """Loads and standardises the grids one at a time; yields descriptors for fusion."""

    def __init__(
        self,
        names: list[str],
        raw_dir: Path,
        mean: float,
        std: float,
        descriptors: dict[str, np.ndarray] | None = None,
    ):
        self.names = names
        self.raw_dir = raw_dir
        self.mean = mean
        self.std = std
        self.descriptors = descriptors

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        name = self.names[idx]
        voxel = np.load(self.raw_dir / f"{name}.npy").astype(np.float32)
        voxel = np.clip(voxel, a_min=None, a_max=0)  # same clipping as in training
        voxel = ((torch.tensor(voxel) - self.mean) / (self.std + 1e-8)).unsqueeze(0)

        if self.descriptors is not None:
            desc = torch.tensor(self.descriptors[name], dtype=torch.float32)
            return voxel, desc

        return voxel


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main() -> None:
    if not SPLITS_JSON.exists():
        fail(
            f"fold_splits.json not found at {SPLITS_JSON} (written by "
            "prepare_experiment.py)"
        )
    log(f"Reading fold splits from: {SPLITS_JSON}")
    with SPLITS_JSON.open() as f:
        fold_splits = json.load(f)

    # fold_results.json is written once a fold's training has ended; before that,
    # best.ckpt already exists and would give predictions of an unfinished model
    unfinished = [
        k
        for k in fold_splits
        if not (experiment_dir / k / "fold_results.json").exists()
    ]
    if unfinished:
        fail(f"{', '.join(unfinished)} of {experiment_dir} have not finished training")
    if (OUTPUT_DIR / "predictions_oof.csv").exists() and not args.overwrite:
        fail(
            f"{OUTPUT_DIR} already holds predictions; pass --overwrite to replace them"
        )
    OUTPUT_DIR.mkdir(exist_ok=True)

    for path in (CSV_PATH, DESCRIPTOR_CSV):
        if path is not None and not Path(path).exists():
            fail(f"CSV not found at {path}")

    # True log10 D of the validation structures, same transform as in training
    names_set = {
        n
        for key, fold in fold_splits.items()
        if key.startswith("fold_")
        for n in fold["val_names"]
    }
    truth_map = {n: v for n, v in load_target_log10(CSV_PATH).items() if n in names_set}

    name_to_desc = None
    if arch_info.needs_descriptors:
        name_to_desc = load_descriptor_table(DESCRIPTOR_CSV)

    results = []

    fold_numbers = sorted(
        int(key.split("_")[1]) for key in fold_splits if key.startswith("fold_")
    )
    log(f"Found {len(fold_numbers)} fold(s) in fold_splits.json: {fold_numbers}")

    ModelClass = get_model_class(architecture)

    for fold_idx in fold_numbers:
        fold_key = f"fold_{fold_idx}"
        fold_val_names = fold_splits[fold_key]["val_names"]

        log(
            f"\n--- Processing {fold_key} (Validating on {len(fold_val_names)} "
            "structures) ---"
        )

        # The fold's normalisation statistics, as saved by training
        stats = load_normalization_stats(
            experiment_dir / fold_key / NORMALIZATION_STATS
        )

        fold_descriptors = None
        if arch_info.needs_descriptors:
            X_val_desc = np.array(
                [name_to_desc[n] for n in fold_val_names], dtype=np.float32
            )
            X_val_desc_scaled = scale_descriptors(
                X_val_desc,
                stats["descriptor_mean"],
                stats["descriptor_std"],
                stats["descriptor_binary_mask"],
            )
            fold_descriptors = {
                n: X_val_desc_scaled[i] for i, n in enumerate(fold_val_names)
            }

        dataset = LazyVoxelsDataset(
            names=fold_val_names,
            raw_dir=RAW_DIR,
            mean=stats["grid_mean"],
            std=stats["grid_std"],
            descriptors=fold_descriptors,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        ckpt_path = experiment_dir / fold_key / "checkpoints" / "best.ckpt"
        if not ckpt_path.exists():
            fail(f"Checkpoint not found at {ckpt_path}")

        model = ModelClass.load_from_checkpoint(ckpt_path, grid_size=grid_size)
        model.eval()
        model.freeze()
        model.to(DEVICE)

        with torch.no_grad():
            for batch_idx, batch in enumerate(
                tqdm(loader, desc=f"Predicting {fold_key}", disable=not args.verbose)
            ):
                if arch_info.needs_descriptors:
                    batch_grid, batch_desc = batch
                    batch_grid = batch_grid.to(DEVICE)
                    batch_desc = batch_desc.to(DEVICE)
                    preds = model(batch_grid, batch_desc).squeeze(-1).cpu().numpy()
                else:
                    batch_grid = batch.to(DEVICE)
                    preds = model(batch_grid).squeeze(-1).cpu().numpy()

                start_i = batch_idx * args.batch_size
                end_i = start_i + preds.shape[0]
                batch_names = fold_val_names[start_i:end_i]

                for i, name in enumerate(batch_names):
                    results.append(
                        {
                            "structure_name": name,
                            "real_logD": truth_map[name],
                            "pred_logD": preds[i],
                            "source_fold": fold_idx,
                        }
                    )

        del model
        torch.cuda.empty_cache()
        gc.collect()
        if not args.verbose:
            print(f"  {fold_key}  {len(fold_val_names):,} structures predicted")

    df_results = pd.DataFrame(results)
    df_results.to_csv(OUTPUT_DIR / "predictions_oof.csv", index=False)

    y_true = df_results["real_logD"].values
    y_pred = df_results["pred_logD"].values
    metrics = {
        "OOF_R2": float(r2_score(y_true, y_pred)),
        "OOF_MAE": float(mean_absolute_error(y_true, y_pred)),
        "OOF_MSE": float(mean_squared_error(y_true, y_pred)),
        "OOF_RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "Total_Samples": len(df_results),
    }
    with (OUTPUT_DIR / "metrics_oof.json").open("w") as f:
        json.dump(metrics, f, indent=4)

    log("\n--- Out-of-Fold (OOF) Global Metrics ---")
    log(json.dumps(metrics, indent=4))

    header = f"{gas} {grid_size}  {architecture}"
    if arch_info.needs_descriptors:
        header += f"  {descriptor_type}  injection {injection_point}"
    print(header)
    print(f"  folder  {args.experiment_dir}")
    print(
        f"  OOF     MAE {metrics['OOF_MAE']:.4f}  RMSE {metrics['OOF_RMSE']:.4f}  "
        f"R2 {metrics['OOF_R2']:.4f}  ({metrics['Total_Samples']:,} structures)"
    )
    print("  output  prediction/predictions_oof.csv, prediction/metrics_oof.json")


if __name__ == "__main__":
    main()
