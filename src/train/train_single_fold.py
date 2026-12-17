#!/usr/bin/env python

"""Trains one fold of a K-fold experiment, for any architecture in model/registry.py.

Called once per fold by prepare_experiment.py --run, or by hand with its printed
commands.
"""

import argparse
import logging
import subprocess
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import lightning as L
import pandas as pd
import torch
from lightning.pytorch import seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.append(str(Path(__file__).parent.parent))

from callbacks import EpochLogger
from descriptor_sets import DESCRIPTOR_SETS, binary_descriptor_mask
from model.registry import ARCHITECTURE_INFO, get_architecture_info, get_model_class
from my_utils import (
    NORMALIZATION_STATS,
    Flip,
    Identity,
    Reflect,
    Rotate90,
    VoxelsDataset,
    descriptor_stats,
    grid_stats,
    load_fold_data,
    save_normalization_stats,
    scale_descriptors,
)

warnings.filterwarnings("ignore", ".*does not have many workers.*")

# --------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Train a single fold of K-fold CV")
parser.add_argument(
    "--architecture",
    type=str,
    required=True,
    choices=list(ARCHITECTURE_INFO.keys()),
    help="Model architecture (see model/registry.py)",
)
parser.add_argument("--fold_num", type=int, required=True, help="Fold number")
parser.add_argument(
    "--split_file", type=str, required=True, help="Path to fold_splits.json"
)
parser.add_argument("--gas", type=str, required=True, help="Gas type")
parser.add_argument(
    "--grid_size", type=int, required=True, help="Size of the voxel grid"
)
parser.add_argument("--lr", type=float, required=True, help="Learning rate")
parser.add_argument("--dropout", type=float, required=True, help="Dropout rate")
parser.add_argument("--batch_size", type=int, required=True, help="Batch size")
parser.add_argument("--epochs", type=int, required=True, help="Number of epochs")
parser.add_argument(
    "--experiment_dir", type=str, required=True, help="Base experiment directory"
)
parser.add_argument(
    "--voxel_dir", type=str, required=True, help="Path to voxel data directory"
)
parser.add_argument(
    "--csv_path",
    type=str,
    required=True,
    help="Diffusion coefficient CSV (data/dcoeff/data_diffusion_<gas>.csv); targets = "
    "log10 D",
)
parser.add_argument(
    "--accelerator",
    type=str,
    default="auto",
    choices=["auto", "gpu", "cpu", "mps"],
    help="Lightning accelerator (default: auto, GPU if available)",
)
parser.add_argument(
    "--num_workers",
    type=int,
    default=0,
    help="DataLoader worker processes (default: 0)",
)

fusion_group = parser.add_argument_group(
    "fusion-only arguments",
    "Required when --architecture is 'fusion' or 'fusion-maxpool'; ignored otherwise.",
)
fusion_group.add_argument(
    "--descriptor_type",
    type=str,
    choices=list(DESCRIPTOR_SETS),
    default=None,
    help="Descriptor set: poro, ene (energy only) or poro+ene",
)
fusion_group.add_argument(
    "--injection_point",
    type=int,
    choices=[20, 84],
    default=None,
    help="Network layer to inject descriptors",
)
fusion_group.add_argument(
    "--descriptor_csv",
    type=str,
    default=None,
    help="Descriptor CSV (data/descriptors/<gas>/<set>.csv)",
)

args = parser.parse_args()

arch_info = get_architecture_info(args.architecture)
if arch_info.needs_descriptors and None in (
    args.descriptor_type,
    args.injection_point,
    args.descriptor_csv,
):
    parser.error(
        f"--architecture {args.architecture} requires --descriptor_type, "
        "--injection_point and --descriptor_csv"
    )

fold_save_dir = Path(args.experiment_dir) / f"fold_{args.fold_num}"

# --------------------------------------------------------------------------------------
# Logging Setup
# --------------------------------------------------------------------------------------

fold_save_dir.mkdir(parents=True, exist_ok=True)
# Stays open for the whole script: stdout and stderr point to it
_log_file = (fold_save_dir / "train_log.txt").open("a")

sys.stdout = _log_file
sys.stderr = _log_file  # also catches warnings, e.g. the pin_memory warning

for _logger_name in ("lightning.pytorch", "lightning.fabric"):
    _logger = logging.getLogger(_logger_name)
    _logger.handlers = [logging.StreamHandler(_log_file)]
    _logger.propagate = False

script_start_time = time.time()
print(
    f"[FOLD {args.fold_num}] {args.architecture} starting @ "
    f"{datetime.now().strftime('%H:%M:%S')}"
)

# --------------------------------------------------------------------------------------
# Data Loading
# --------------------------------------------------------------------------------------

print(f"\n[FOLD {args.fold_num}] Loading data")
data_load_start = time.time()

X_train, X_train_descriptors, X_val, X_val_descriptors, y_train, y_val = load_fold_data(
    args.fold_num,
    args.split_file,
    args.voxel_dir,
    args.csv_path,
    descriptor_csv=args.descriptor_csv if arch_info.needs_descriptors else None,
)

data_load_time = time.time() - data_load_start
print(
    f"    Data loading completed in {data_load_time:.2f}s ({data_load_time / 60:6.2f}m)"
)

# Fixed seed per fold, so reruns of a fold are reproducible
seed_everything(42 + args.fold_num)

# Grid mean and standard deviation over the training fold, for standardisation
X_train_mean, X_train_std = grid_stats(X_train)

print(f"    Calculated Mean: {X_train_mean:.4f}, Std: {X_train_std:.4f}")

if arch_info.needs_descriptors:
    print(
        f"\n[FOLD {args.fold_num}] Normalizing descriptors @ "
        f"{datetime.now().strftime('%H:%M:%S')}"
    )
    desc_df = pd.read_csv(args.descriptor_csv)
    binary_mask = binary_descriptor_mask(desc_df)
    descriptor_mean, descriptor_std = descriptor_stats(X_train_descriptors, binary_mask)
    X_train_descriptors = scale_descriptors(
        X_train_descriptors, descriptor_mean, descriptor_std, binary_mask
    )
    X_val_descriptors = scale_descriptors(
        X_val_descriptors, descriptor_mean, descriptor_std, binary_mask
    )
    unscaled = [c for c, b in zip(desc_df.columns[1:], binary_mask, strict=True) if b]
    print(
        f"    Descriptor normalization applied ({X_train_descriptors.shape[1]} "
        f"columns, left unscaled: {unscaled or 'none'})"
    )
    # Saved so that prediction uses exactly these statistics
    save_normalization_stats(
        fold_save_dir / NORMALIZATION_STATS,
        X_train_mean,
        X_train_std,
        descriptor_mean,
        descriptor_std,
        binary_mask,
    )
else:
    save_normalization_stats(
        fold_save_dir / NORMALIZATION_STATS, X_train_mean, X_train_std
    )

# Transforms: training grids are standardised and randomly rotated, flipped or
# reflected; validation grids are only standardised
print(
    f"\n[FOLD {args.fold_num}] Preparing transforms @ "
    f"{datetime.now().strftime('%H:%M:%S')}"
)

standardization = transforms.Normalize(X_train_mean, X_train_std)
augmentation = transforms.Compose(
    [
        standardization,
        transforms.RandomChoice([Rotate90(), Flip(), Reflect(), Identity()]),
    ]
)

print(
    f"[FOLD {args.fold_num}] Creating DataLoaders @ "
    f"{datetime.now().strftime('%H:%M:%S')}"
)

train_loader = DataLoader(
    VoxelsDataset(
        X=X_train,
        y=y_train,
        X_descriptors=X_train_descriptors,
        transform_X=augmentation,
    ),
    batch_size=args.batch_size,
    shuffle=True,
    pin_memory=True,
    num_workers=args.num_workers,
)

val_loader = DataLoader(
    VoxelsDataset(
        X=X_val, y=y_val, X_descriptors=X_val_descriptors, transform_X=standardization
    ),
    batch_size=1,
    pin_memory=True,
    num_workers=args.num_workers,
)

# --------------------------------------------------------------------------------------
# Model and Trainer
# --------------------------------------------------------------------------------------

print(
    f"\n[FOLD {args.fold_num}] Setting up model and trainer @ "
    f"{datetime.now().strftime('%H:%M:%S')}"
)

checkpoint_callback = ModelCheckpoint(
    filename="best",
    monitor="val_MAE",  # same metric as the epoch reported by fold_results.py
    save_last=True,
    save_top_k=1,
    mode="min",
    dirpath=fold_save_dir / "checkpoints",
    enable_version_counter=False,
)

csv_logger = CSVLogger(save_dir=fold_save_dir, name="", version="")

callbacks = [checkpoint_callback, EpochLogger(interval=10)]

trainer = L.Trainer(
    enable_progress_bar=False,
    log_every_n_steps=50,
    accelerator=args.accelerator,
    max_epochs=args.epochs,
    callbacks=callbacks,
    logger=csv_logger,
)

ModelClass = get_model_class(args.architecture)

model_kwargs = dict(
    dropout_rate=args.dropout,
    lr=args.lr,
    grid_size=args.grid_size,
    batch_size=args.batch_size,
)
if arch_info.needs_descriptors:
    model_kwargs["n_descriptors"] = X_train_descriptors.shape[1]
    model_kwargs["injection_point"] = args.injection_point

with trainer.init_module():
    litmodel = ModelClass(**model_kwargs)
    final_block = getattr(litmodel.model, arch_info.bias_init_attr)
    torch.nn.init.constant_(final_block[-1].bias, float(y_train.mean()))

# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

print(
    f"\n[FOLD {args.fold_num}] Starting training @ "
    f"{datetime.now().strftime('%H:%M:%S')}"
)
print("-" * 70)

training_start = time.time()
trainer.fit(litmodel, train_dataloaders=train_loader, val_dataloaders=val_loader)
training_elapsed = time.time() - training_start

# --------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------

total_elapsed = time.time() - script_start_time

print(
    f"[FOLD {args.fold_num}] Done: data_load={data_load_time:.1f}s "
    f"train={training_elapsed:.1f}s "
    f"total={total_elapsed:.1f}s ({training_elapsed / args.epochs:.3f}s/epoch) -> "
    f"{fold_save_dir}"
)

# --------------------------------------------------------------------------------------
# Fold Results (fold_results.py)
# --------------------------------------------------------------------------------------

print(f"[FOLD {args.fold_num}] Logging results @ {datetime.now().strftime('%H:%M:%S')}")

results_script_path = (
    Path(__file__).resolve().parent.parent / "result" / "fold_results.py"
)

# fold_results.py reads the timing from train_log.txt: write the buffered lines first
_log_file.flush()
# check=True: a fold without fold_results.json must not count as a finished fold.
# --overwrite: a retrained fold must not keep the previous run's results.
subprocess.run(
    [
        sys.executable,
        str(results_script_path),
        "--experiment_dir",
        args.experiment_dir,
        "--fold",
        str(args.fold_num),
        "--overwrite",
    ],
    check=True,
    stdout=_log_file,
    stderr=_log_file,
)

_log_file.close()
