#!/usr/bin/env python

"""Prepares a K-fold experiment and optionally runs its folds on this machine.

Creates the experiment folder, checks that every structure in the structure list has a
grid and a diffusion value, computes the K-fold split and writes fold_splits.json and
experiment_config.json. Without --run it only prints a summary; --run launches the folds
in the background, one after another or in parallel with --parallel.
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

# --------------------------------------------------------------------------------------
# Path Setup
# --------------------------------------------------------------------------------------

# Before the arguments, so the --architecture choices can come from model/registry.py
current_script_path = Path(__file__).resolve()
project_root = current_script_path.parent.parent.parent
sys.path.append(str(project_root / "src"))

from descriptor_sets import DESCRIPTOR_SETS, descriptor_csv_path
from model.registry import ARCHITECTURE_INFO, get_architecture_info

# --------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------

arch_help = "\n".join(
    f"    {name:<16} {info.description}" for name, info in ARCHITECTURE_INFO.items()
)

parser = argparse.ArgumentParser(
    description="Prepare a K-Fold cross-validation experiment (local, no scheduler)",
    epilog=(
        f"Architectures (see src/model/registry.py):\n{arch_help}\n\n"
        "Examples:\n"
        "  prepare_experiment.py --architecture base --gas kr --grid_size 25 \\\n"
        "      --lr 0.001 --dropout 0.4 --batch_size 16 --epochs 500 --n_folds 5\n\n"
        "  prepare_experiment.py --architecture fusion-maxpool --gas kr --grid_size 25 "
        "\\\n"
        "      --descriptor_type poro --injection_point 20 \\\n"
        "      --lr 0.001 --dropout 0.4 --batch_size 16 --epochs 500 --n_folds 5\n\n"
        "  # add --run to train every fold here, or --verbose to print each fold's\n"
        "  # command and run them yourself."
    ),
    formatter_class=argparse.RawTextHelpFormatter,
)

parser.add_argument(
    "--architecture",
    type=str,
    required=True,
    choices=list(ARCHITECTURE_INFO.keys()),
    help="Model architecture to prepare/train",
)
parser.add_argument("--gas", type=str, required=True, help="Gas type")
parser.add_argument(
    "--grid_size", type=int, required=True, help="Size of the voxel grid"
)
parser.add_argument(
    "--lr", type=float, default=0.001, help="Learning rate (default 0.001)"
)
parser.add_argument(
    "--dropout", type=float, default=0.4, help="Dropout rate (default 0.4)"
)
parser.add_argument(
    "--batch_size", type=int, default=16, help="Batch size (default 16)"
)
parser.add_argument(
    "--epochs", type=int, default=500, help="Number of epochs (default 500)"
)
parser.add_argument(
    "--n_folds",
    type=int,
    default=5,
    help="Number of folds for cross-validation (default 5)",
)
parser.add_argument(
    "--json",
    type=str,
    default="sample.json",
    help="Structure list in data/structure_lists/<gas>/ (default: sample.json)",
)
parser.add_argument(
    "--accelerator",
    type=str,
    default="auto",
    choices=["auto", "gpu", "cpu", "mps"],
    help="Lightning accelerator passed to each fold (default: auto, GPU if available)",
)
parser.add_argument(
    "--num_workers",
    type=int,
    default=0,
    help="DataLoader worker processes passed to each fold (default: 0)",
)
parser.add_argument(
    "--overwrite",
    action="store_true",
    help="Move a trained run in this folder aside (<run>_replaced_<date-time>) and "
    "start a new one",
)
parser.add_argument(
    "--verbose",
    action="store_true",
    help="Print every setup step, the full configuration and the fold commands "
    "(default: a short summary)",
)
parser.add_argument(
    "--run",
    action="store_true",
    help="Train every fold here, then aggregate them (default: only prepare)",
)
parser.add_argument(
    "--parallel",
    action="store_true",
    help="Run folds concurrently instead of one-at-a-time (default: sequential)",
)
parser.add_argument(
    "--max_parallel",
    type=int,
    default=None,
    help="Maximum number of folds running at once with --parallel (default: all)",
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
    help="FC layer width where descriptors are injected",
)

args = parser.parse_args()

arch_info = get_architecture_info(args.architecture)
if arch_info.needs_descriptors and (
    args.descriptor_type is None or args.injection_point is None
):
    parser.error(
        f"--architecture {args.architecture} requires --descriptor_type and "
        "--injection_point"
    )
if args.n_folds < 2:
    parser.error("--n_folds must be at least 2 (K-fold cross-validation)")
# BatchNorm cannot normalise a training batch of a single structure
if args.batch_size < 2:
    parser.error("--batch_size must be at least 2")
if args.max_parallel is not None and not args.parallel:
    parser.error("--max_parallel requires --parallel")


def log(*parts: Any) -> None:
    """Prints setup details, only with --verbose."""
    if args.verbose:
        print(*parts)


def fail(message: str) -> None:
    """Prints an error to stderr and stops the script."""
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


log(f"\nPreparation script started @ {datetime.now().strftime('%H:%M:%S')}")
log(f"Project Root detected: {project_root}")

# --------------------------------------------------------------------------------------
# Experiment Paths
# --------------------------------------------------------------------------------------

exp_name = (
    f"lr{args.lr}_do{args.dropout}_bs{args.batch_size}_epochs{args.epochs}"
    f"_{args.n_folds}kfold_{arch_info.name_abbrev}"
)
if arch_info.needs_descriptors:
    exp_name += f"_{args.descriptor_type}-{args.injection_point}"

exp_dir = project_root / "experiments" / args.gas / str(args.grid_size) / exp_name

voxel_dir = project_root / "data" / "voxel" / args.gas / str(args.grid_size) / "raw"
names_json_path = project_root / "data" / "structure_lists" / args.gas / args.json

# Targets always come from the diffusion coefficient CSV; fusion models also read a
# descriptor CSV.
csv_path = project_root / "data" / "dcoeff" / f"data_diffusion_{args.gas}.csv"
descriptor_csv = None
if arch_info.needs_descriptors:
    descriptor_csv = Path(
        descriptor_csv_path(project_root / "data", args.descriptor_type, args.gas)
    )

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

log(f"\nExperiment dir: {exp_dir}")
log(f"\nArchitecture:           {args.architecture}")
if arch_info.needs_descriptors:
    log(f"   Descriptor Type:     {args.descriptor_type}")
    log(f"   Injection Point:     {args.injection_point}")
log("\nHyperparameters:")
log(f"   Gas:                  {args.gas}")
log(f"   Grid Size:            {args.grid_size}")
log(f"   Learning Rate:        {args.lr}")
log(f"   Dropout:              {args.dropout}")
log(f"   Batch Size:           {args.batch_size}")
log(f"   Epochs:               {args.epochs}")
log(f"   Number of Folds:      {args.n_folds}")
log(f"   Names JSON:           {args.json}")
log(f"   Accelerator:          {args.accelerator}")
log(f"   DataLoader workers:   {args.num_workers}")
if args.run:
    mode = "parallel" if args.parallel else "sequential"
    cap = str(args.max_parallel) if args.max_parallel else "no cap"
    log(
        f"   Run mode:             launch ({mode}{', ' + cap if args.parallel else ''})"
    )
else:
    log("   Run mode:             dry run (just print commands)")

# --------------------------------------------------------------------------------------
# Experiment Folder
# --------------------------------------------------------------------------------------


def previous_run_markers(exp_path: Path) -> list[str]:
    """Returns the files that show the folder was already launched or trained."""
    markers = [
        name
        for name in (
            "job_submission_info.json",
            "kfold_results.json",
        )
        if (exp_path / name).exists()
    ]
    markers += [
        str(p.relative_to(exp_path))
        for p in sorted(exp_path.glob("fold_*/checkpoints/*.ckpt"))[:3]
    ]
    return markers


markers = previous_run_markers(exp_dir) if exp_dir.exists() else []
if markers and not args.overwrite:
    fail(
        f"{exp_dir} already holds a launched or trained experiment "
        f"({', '.join(markers)}). Move it away first, or pass --overwrite to move it "
        "aside and start a new run."
    )

# The folder name holds only the hyperparameters: runs on two lists would share it
splits_path = exp_dir / "fold_splits.json"
if splits_path.exists() and not args.overwrite:
    previous_list = json.loads(splits_path.read_text())["fold_1"]["names_json"]
    if previous_list != args.json:
        fail(
            f"{exp_dir} was prepared from {previous_list}, not {args.json}. Move it "
            "away first, or pass --overwrite."
        )

# --------------------------------------------------------------------------------------
# Structure Validation
# --------------------------------------------------------------------------------------

log(
    f"\n[SETUP] Loading structure names from {args.json} @ "
    f"{datetime.now().strftime('%H:%M:%S')}"
)

if not names_json_path.exists():
    fail(f"Names JSON file not found at {names_json_path}")

with names_json_path.open() as f:
    all_names = json.load(f)["names"]

n_samples = len(all_names)
log(f"    Found {n_samples} structures in {args.json}")

log(f"\n[SETUP] Validating voxel files @ {datetime.now().strftime('%H:%M:%S')}")

if not voxel_dir.exists():
    fail(f"Voxel directory not found at {voxel_dir}")

existing_voxels = {p.name[:-4] for p in voxel_dir.iterdir() if p.name.endswith(".npy")}
missing_files = [name for name in all_names if name not in existing_voxels]

if missing_files:
    listed = "\n".join(f"  - {name}" for name in missing_files[:10])
    more = (
        f"\n  ... and {len(missing_files) - 10} more" if len(missing_files) > 10 else ""
    )
    fail(
        f"{len(missing_files)} structure(s) in {args.json} have no corresponding .npy "
        f"file:\n{listed}{more}"
    )

log(f"    All {n_samples} structures have corresponding .npy files")

log(f"\n[SETUP] Validating against CSV @ {datetime.now().strftime('%H:%M:%S')}")

for path in (csv_path, descriptor_csv):
    if path is not None and not path.exists():
        fail(f"CSV not found at {path}")

# Every structure needs a target, and for fusion a descriptor row. Dropping one instead
# would give a fusion run other folds than a base run on the same list.
csv_names = {csv_path: set(pd.read_csv(csv_path)["MOF Name"].astype(str))}
if descriptor_csv is not None:
    csv_names[descriptor_csv] = set(pd.read_csv(descriptor_csv).iloc[:, 0].astype(str))
for path, names in csv_names.items():
    missing_rows = [name for name in all_names if name not in names]
    if missing_rows:
        fail(
            f"{len(missing_rows)} structure(s) in {args.json} have no row in {path}, "
            f"e.g. {missing_rows[:5]}"
        )

log(f"    All {n_samples} structures have a row in every CSV")

# --------------------------------------------------------------------------------------
# K-Fold Split
# --------------------------------------------------------------------------------------

log(f"\n[SETUP] Computing KFold splits @ {datetime.now().strftime('%H:%M:%S')}")

# Fixed seed: experiments on the same structure list get identical folds, so models
# can be compared fold by fold (the XGBoost baseline reuses these splits).
indices = np.arange(n_samples)
splits = KFold(n_splits=args.n_folds, shuffle=True, random_state=42).split(indices)

fold_splits = {}
for fold_num, (train_idx, val_idx) in enumerate(splits, 1):
    fold_splits[f"fold_{fold_num}"] = {
        "fold_number": fold_num,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "train_names": [all_names[i] for i in train_idx],
        "val_names": [all_names[i] for i in val_idx],
        "names_json": args.json,
    }
    log(f"    Fold {fold_num}: {len(train_idx)} train, {len(val_idx)} val")

# A last training batch of one structure would also hit the BatchNorm limit
one_left = [
    k for k, fold in fold_splits.items() if fold["n_train"] % args.batch_size == 1
]
if one_left:
    fail(
        f"{', '.join(one_left)}: the last training batch would hold one structure "
        f"(n_train % {args.batch_size} == 1). Choose another --batch_size."
    )

# --overwrite keeps the previous run, moved aside, so a folder holds one training only
if markers:
    replaced = exp_dir.with_name(
        f"{exp_dir.name}_replaced_{datetime.now():%Y%m%d-%H%M%S}"
    )
    exp_dir.rename(replaced)
    print(f"Moved the previous run to {replaced.relative_to(project_root)}")

# Created only now, so a failed check leaves no empty experiment folder
for fold_num in range(1, args.n_folds + 1):
    (exp_dir / f"fold_{fold_num}" / "checkpoints").mkdir(parents=True, exist_ok=True)
log(f"    Created experiment structure in: {exp_dir}")

splits_file = exp_dir / "fold_splits.json"
with splits_file.open("w") as f:
    json.dump(fold_splits, f, indent=4)

log(f"    Saved splits to: {splits_file}")

# --------------------------------------------------------------------------------------
# Experiment Config
# --------------------------------------------------------------------------------------

log(
    f"\n[SETUP] Saving experiment configuration @ {datetime.now().strftime('%H:%M:%S')}"
)

# Paths relative to the repo root: the config stays valid on another machine
experiment_config = {
    "timestamp": datetime.now().isoformat(),
    "experiment_name": exp_name,
    "base_directory": str(exp_dir.relative_to(project_root)),
    "architecture": args.architecture,
    "hyperparameters": {
        "gas": args.gas,
        "gridsize": args.grid_size,
        "learning_rate": args.lr,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "descriptor_type": args.descriptor_type,
        "injection_point": args.injection_point,
    },
    "dataset": {
        "total_files": n_samples,
        "valid_samples": n_samples,
        "voxel_directory": str(voxel_dir.relative_to(project_root)),
        "csv_file": str(csv_path.relative_to(project_root)),
        "descriptor_file": (
            str(descriptor_csv.relative_to(project_root)) if descriptor_csv else None
        ),
    },
    "kfold_config": {
        "n_splits": args.n_folds,
        "shuffle": True,
        "random_state": 42,
        "splits_file": "fold_splits.json",
    },
}

config_file = exp_dir / "experiment_config.json"
with config_file.open("w") as f:
    json.dump(experiment_config, f, indent=4, default=str)

log(f"    Saved config to: {config_file}")

# --------------------------------------------------------------------------------------
# Fold Commands
# --------------------------------------------------------------------------------------

train_script = project_root / "src" / "train" / "train_single_fold.py"

fold_commands = []
for fold_num in range(1, args.n_folds + 1):
    cmd = [
        sys.executable,
        "-u",
        str(train_script),
        "--architecture",
        args.architecture,
        "--fold_num",
        str(fold_num),
        "--split_file",
        str(splits_file),
        "--gas",
        args.gas,
        "--grid_size",
        str(args.grid_size),
        "--lr",
        str(args.lr),
        "--dropout",
        str(args.dropout),
        "--batch_size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--experiment_dir",
        str(exp_dir),
        "--voxel_dir",
        str(voxel_dir),
        "--csv_path",
        str(csv_path),
        "--accelerator",
        args.accelerator,
        "--num_workers",
        str(args.num_workers),
    ]
    if arch_info.needs_descriptors:
        cmd += [
            "--descriptor_type",
            args.descriptor_type,
            "--injection_point",
            str(args.injection_point),
            "--descriptor_csv",
            str(descriptor_csv),
        ]
    fold_commands.append(cmd)

# --------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------


def span(values: list[int]) -> str:
    """Formats the range of fold sizes, or the single value if all are equal."""
    return (
        f"{min(values):,}"
        if min(values) == max(values)
        else f"{min(values):,}-{max(values):,}"
    )


header = f"{args.gas} {args.grid_size}  {args.architecture}"
if arch_info.needs_descriptors:
    header += f"  {args.descriptor_type}  injection {args.injection_point}"
n_train = [fold["n_train"] for fold in fold_splits.values()]
n_val = [fold["n_val"] for fold in fold_splits.values()]
if not args.run:
    run = "not started (dry run): add --run, or --verbose to print the fold commands"
elif args.parallel:
    run = f"{args.max_parallel or args.n_folds} folds at a time"
else:
    run = "one fold at a time"

print(header)
print(f"  folder  {exp_dir.relative_to(project_root)}")
print(
    f"  train   lr {args.lr}  dropout {args.dropout}  batch {args.batch_size}  epochs "
    f"{args.epochs}"
)
print(
    f"  data    {args.json}: {n_samples:,} structures, {args.n_folds} folds (train "
    f"{span(n_train)}, val {span(n_val)})"
)
print(f"  run     {run}")

# --------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------


def train_fold(fold_num: int) -> None:
    """Trains one fold; its output goes to fold_<n>/train_log.txt."""
    started = datetime.now()
    subprocess.run(fold_commands[fold_num - 1], cwd=project_root, check=True)
    minutes = (datetime.now() - started).total_seconds() / 60
    print(f"  fold {fold_num}/{args.n_folds} done ({minutes:.1f} min)", flush=True)


if args.run:
    print(
        f"  log     {exp_dir.relative_to(project_root)}/fold_<n>/train_log.txt",
        flush=True,
    )
    if args.parallel:
        with ThreadPoolExecutor(max_workers=args.max_parallel or args.n_folds) as pool:
            # list() re-raises the first failed fold
            list(pool.map(train_fold, range(1, args.n_folds + 1)))
    else:
        for fold_num in range(1, args.n_folds + 1):
            train_fold(fold_num)
    subprocess.run(
        [
            sys.executable,
            str(project_root / "src" / "result" / "kfold_results.py"),
            "--experiment_dir",
            str(exp_dir.relative_to(project_root)),
            "--overwrite",
        ],
        cwd=project_root,
        check=True,
    )
else:
    for fold_num, cmd in enumerate(fold_commands, 1):
        log(f"    # Fold {fold_num}")
        log(f"    {' '.join(cmd)}\n")
print()
