"""Predicts log10 D of one structure outside the dataset with the fold models of a run.

The grid is read from data/voxel/<gas>/<grid_size>/raw/<name>.npy, written by
generate_voxels.py. Each fold model standardises the grid with the statistics of its
own training set. The prediction is the mean over the folds.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------------------------
# Path Setup
# --------------------------------------------------------------------------------------

# Before importing model.registry and my_utils
SCRIPTS_PATH = Path(__file__).resolve().parent.parent
sys.path.append(str(SCRIPTS_PATH))

from model.registry import get_architecture_info, get_model_class
from my_utils import NORMALIZATION_STATS, load_normalization_stats

# --------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Prediction of one new structure with the fold models of a K-fold run"
)
parser.add_argument(
    "--experiment_dir",
    type=str,
    required=True,
    help="Experiment folder; its experiment_config.json gives the architecture, gas "
    "and grid size",
)
parser.add_argument(
    "--name",
    type=str,
    required=True,
    help="Structure name: the CIF name without .cif, as given to generate_voxels.py",
)

args = parser.parse_args()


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
n_folds = int(exp_config["kfold_config"]["n_splits"])

# --------------------------------------------------------------------------------------
# Experiment Paths
# --------------------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_DIR = SCRIPTS_PATH.parent / "data"
GRID_PATH = DATA_DIR / "voxel" / gas / str(grid_size) / "raw" / f"{args.name}.npy"
SPLITS_JSON = experiment_dir / "fold_splits.json"

# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def main() -> None:
    if get_architecture_info(architecture).needs_descriptors:
        fail(
            f"{architecture} models also need the descriptors of the structure; "
            "this script predicts with base and base-maxpool models only"
        )

    if not SPLITS_JSON.exists():
        fail(
            f"fold_splits.json not found at {SPLITS_JSON} (written by "
            "prepare_experiment.py)"
        )
    with SPLITS_JSON.open() as f:
        fold_splits = json.load(f)
    fold_keys = sorted(
        (k for k in fold_splits if k.startswith("fold_")),
        key=lambda k: int(k.split("_")[1]),
    )
    if len(fold_keys) != n_folds:
        fail(
            f"{SPLITS_JSON} holds {len(fold_keys)} folds, experiment_config.json "
            f"expects {n_folds}"
        )

    # fold_results.json is written once a fold's training has ended; before that,
    # best.ckpt already exists and would give predictions of an unfinished model
    unfinished = [
        k for k in fold_keys if not (experiment_dir / k / "fold_results.json").exists()
    ]
    if unfinished:
        fail(f"{', '.join(unfinished)} of {experiment_dir} have not finished training")

    # A structure of the dataset was in the training set of all folds but one, so the
    # mean over the folds would not be a prediction
    if any(
        args.name in fold_splits[k]["train_names"]
        or args.name in fold_splits[k]["val_names"]
        for k in fold_keys
    ):
        fail(
            f"{args.name} is in the dataset of {experiment_dir}; its prediction is in "
            "prediction/predictions_oof.csv (predict_kfold.py)"
        )

    if not GRID_PATH.exists():
        fail(
            f"Grid not found at {GRID_PATH}; generate it first with "
            f"generate_voxels.py --gas {gas} --grid_size {grid_size}"
        )
    voxel = np.load(GRID_PATH).astype(np.float32)
    if voxel.shape != (grid_size,) * 3:
        fail(
            f"{GRID_PATH} has shape {voxel.shape}; the models of {experiment_dir} "
            f"expect {(grid_size,) * 3}"
        )
    # Same clipping and standardisation as in predict_kfold.py: keep them in sync
    voxel = torch.tensor(np.clip(voxel, a_min=None, a_max=0))

    ModelClass = get_model_class(architecture)
    preds = []
    for fold_key in fold_keys:
        fold_dir = experiment_dir / fold_key
        stats = load_normalization_stats(fold_dir / NORMALIZATION_STATS)
        x = (voxel - stats["grid_mean"]) / (stats["grid_std"] + 1e-8)
        x = x.unsqueeze(0).unsqueeze(0).to(DEVICE)  # (batch, channel, N, N, N)

        ckpt_path = fold_dir / "checkpoints" / "best.ckpt"
        if not ckpt_path.exists():
            fail(f"Checkpoint not found at {ckpt_path}")
        model = ModelClass.load_from_checkpoint(ckpt_path, grid_size=grid_size)
        model.eval()
        model.freeze()
        model.to(DEVICE)
        with torch.no_grad():
            preds.append(float(model(x).squeeze()))

    preds = np.array(preds)
    mean = preds.mean()

    print(f"{gas} {grid_size}  {architecture}")
    print(f"  folder     {args.experiment_dir}")
    print(f"  structure  {args.name}")
    for fold_key, pred in zip(fold_keys, preds, strict=True):
        print(f"  {fold_key:<9}  log10 D {pred:.4f}")
    print(f"  mean       log10 D {mean:.4f}  (std over folds {preds.std():.4f})")
    print(f"             D {10**mean:.3e} cm²/s")


if __name__ == "__main__":
    main()
