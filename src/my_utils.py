"""Dataset, transforms and fold data loading shared by training and prediction.

All transforms assume an input of shape (1, N, N, N).
"""

import json
from collections.abc import Callable
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class VoxelsDataset(Dataset):
    """Yields (grid, target), or (grid, descriptors, target) for fusion models."""

    def __init__(
        self,
        X: list[np.ndarray],
        y: np.ndarray | None = None,
        X_descriptors: np.ndarray | None = None,
        transform_X: Callable | None = None,
        transform_y: Callable | None = None,
    ) -> None:
        self.transform_X = transform_X
        self.transform_y = transform_y
        self.X = X
        self.y = y
        self.X_descriptors = X_descriptors

    def __len__(self) -> int:
        return len(self.y) if self.y is not None else len(self.X)

    def __getitem__(self, idx: int) -> torch.Tensor | tuple[torch.Tensor, ...]:
        sample_x = torch.tensor(self.X[idx])

        if self.transform_X is not None:
            sample_x = self.transform_X(sample_x)

        sample_desc = None
        if self.X_descriptors is not None:
            sample_desc = torch.tensor(self.X_descriptors[idx], dtype=torch.float32)

        if self.y is not None:
            sample_y = torch.tensor(self.y[idx])

            if self.transform_y is not None:
                sample_y = self.transform_y(sample_y)

            if sample_desc is not None:
                return sample_x, sample_desc, sample_y
            return sample_x, sample_y

        if sample_desc is not None:
            return sample_x, sample_desc
        return sample_x


class Rotate90:
    """Rotates the grid by 90 degrees in a random plane and direction."""

    def __init__(self) -> None:
        self.planes = list(combinations([1, 2, 3], 2))
        self.n_choices = len(self.planes)

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        plane = self.planes[np.random.choice(self.n_choices)]
        direction = np.random.choice([-1, 1])

        return torch.rot90(sample, k=direction, dims=plane)


class Flip:
    """Flips the grid along a random axis."""

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        axis = np.random.choice([1, 2, 3])

        return torch.flip(sample, [axis])


class Reflect:
    """Swaps two random axes of the grid."""

    def __init__(self) -> None:
        self.planes = list(combinations([1, 2, 3], 2))
        self.n_choices = len(self.planes)

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        plane = self.planes[np.random.choice(self.n_choices)]

        return torch.transpose(sample, *plane)


class Identity:
    """Returns the grid unchanged."""

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        return sample


def load_target_log10(target_csv: str | Path) -> dict[str, float]:
    """Returns log10 D by structure name from data/dcoeff/data_diffusion_<gas>.csv."""
    df = pd.read_csv(target_csv)
    return dict(
        zip(
            df["MOF Name"].astype(str),
            np.log10(df["Diffusion Coefficient (cm²/s)"].astype(float)),
            strict=True,
        )
    )


def load_descriptor_table(descriptor_csv: str | Path) -> dict[str, np.ndarray]:
    """Returns descriptor vectors by name from data/descriptors/<gas>/<set>.csv.

    Boolean flag columns are converted to 0/1.
    """
    df = pd.read_csv(descriptor_csv)
    for col in df.columns[1:]:
        if df[col].dtype == bool:
            df[col] = df[col].astype(float)
    return {str(row[0]): row[1:].astype(np.float32) for row in df.values}


def load_fold_data(
    fold_num: int,
    split_file: str | Path,
    voxel_dir: str | Path,
    target_csv: str | Path,
    descriptor_csv: str | Path | None = None,
) -> tuple[
    list[np.ndarray],
    np.ndarray | None,
    list[np.ndarray],
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
]:
    """Loads the grids, targets and (for fusion) descriptors of one fold."""
    print(
        f"\n[FOLD {fold_num}] Loading fold split information @ "
        f"{datetime.now().strftime('%H:%M:%S')}"
    )

    with Path(split_file).open() as f:
        fold_splits = json.load(f)

    fold_key = f"fold_{fold_num}"
    if fold_key not in fold_splits:
        raise ValueError(f"Fold {fold_num} not found in splits file")

    fold_info = fold_splits[fold_key]

    train_names = fold_info["train_names"]
    val_names = fold_info["val_names"]

    print(
        f"    Train samples: {fold_info['n_train']}, Val samples: {fold_info['n_val']}"
    )

    print(f"    Using structures from: {fold_info['names_json']}")

    print(
        f"\n[FOLD {fold_num}] Loading targets from CSV @ "
        f"{datetime.now().strftime('%H:%M:%S')}"
    )
    name_to_target = load_target_log10(target_csv)
    y_train = np.array(
        [name_to_target[name] for name in train_names], dtype=np.float32
    ).reshape(-1, 1)
    y_val = np.array(
        [name_to_target[name] for name in val_names], dtype=np.float32
    ).reshape(-1, 1)

    X_train_descriptors = None
    X_val_descriptors = None
    if descriptor_csv is not None:
        name_to_desc = load_descriptor_table(descriptor_csv)
        X_train_descriptors = np.array(
            [name_to_desc[name] for name in train_names], dtype=np.float32
        )
        X_val_descriptors = np.array(
            [name_to_desc[name] for name in val_names], dtype=np.float32
        )
        print(f"    Loaded {X_train_descriptors.shape[1]} descriptors per structure")

    print(
        f"    Loaded targets for {len(train_names)} train and {len(val_names)} val "
        "samples"
    )

    print(
        f"\n[FOLD {fold_num}] Loading voxel data @ "
        f"{datetime.now().strftime('%H:%M:%S')}"
    )

    def load_voxels(names: list[str]) -> list[np.ndarray]:
        voxels = []
        for name in names:
            voxel = np.load(Path(voxel_dir) / f"{name}.npy")
            if voxel.ndim != 3:
                raise ValueError(f"{name}: expected a 3D grid, got shape {voxel.shape}")
            voxels.append(voxel[np.newaxis])  # channel first: (1, a, b, c)
        return voxels

    X_train = load_voxels(train_names)
    X_val = load_voxels(val_names)

    print(f"    X_train loaded {len(X_train)} grids")

    print(
        f"\n[FOLD {fold_num}] Preprocessing data @ "
        f"{datetime.now().strftime('%H:%M:%S')}"
    )

    # Repulsive (positive) energies are clipped to 0
    X_train = [np.clip(voxel, a_min=None, a_max=0) for voxel in X_train]
    X_val = [np.clip(voxel, a_min=None, a_max=0) for voxel in X_val]

    min_train = min(voxel.min() for voxel in X_train)
    max_train = max(voxel.max() for voxel in X_train)

    print(f"    X_train range: [{min_train:.4f}, {max_train:.4f}]")
    print(f"    y_train range: [{y_train.min():.4f}, {y_train.max():.4f}]")

    return X_train, X_train_descriptors, X_val, X_val_descriptors, y_train, y_val


def grid_stats(voxels: list[np.ndarray]) -> tuple[float, float]:
    """Returns the mean and std over every voxel of the given (clipped) grids."""
    n_pixels = 0
    running_sum = 0.0
    for voxel in voxels:
        n_pixels += voxel.size
        running_sum += voxel.sum()
    mean = running_sum / n_pixels

    running_sq_diff = 0.0
    for voxel in voxels:
        running_sq_diff += np.sum((voxel - mean) ** 2)
    return float(mean), float(np.sqrt(running_sq_diff / n_pixels))


def descriptor_stats(
    X_train_descriptors: np.ndarray, binary_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the train-fold mean and std of the non-flag descriptor columns.

    `binary_mask` marks the flag columns (see descriptor_sets.binary_descriptor_mask).
    """
    cont = ~np.asarray(binary_mask, dtype=bool)
    cont_mean = np.mean(X_train_descriptors, axis=0)[cont]
    cont_std = np.std(X_train_descriptors, axis=0)[cont]
    cont_std[cont_std == 0] = 1e-6  # constant column: avoid division by zero
    return cont_mean, cont_std


def scale_descriptors(
    X_descriptors: np.ndarray,
    cont_mean: np.ndarray,
    cont_std: np.ndarray,
    binary_mask: np.ndarray,
) -> np.ndarray:
    """Z-scores the non-flag descriptor columns with the given statistics."""
    cont = ~np.asarray(binary_mask, dtype=bool)
    X_scaled = X_descriptors.copy()
    X_scaled[:, cont] = (X_descriptors[:, cont] - cont_mean) / cont_std
    return X_scaled


# Normalisation statistics of a fold, saved as fold_N/normalization_stats.json
NORMALIZATION_STATS = "normalization_stats.json"


def save_normalization_stats(
    path: str | Path,
    grid_mean: float,
    grid_std: float,
    descriptor_mean: np.ndarray | None = None,
    descriptor_std: np.ndarray | None = None,
    binary_mask: np.ndarray | None = None,
) -> None:
    """Writes a fold's normalisation statistics (descriptors only for fusion runs)."""
    stats = {"grid_mean": grid_mean, "grid_std": grid_std}
    if descriptor_mean is not None:
        stats["descriptor_mean"] = [float(v) for v in descriptor_mean]
        stats["descriptor_std"] = [float(v) for v in descriptor_std]
        stats["descriptor_binary_mask"] = [bool(b) for b in binary_mask]
    with Path(path).open("w") as f:
        json.dump(stats, f, indent=4)


def load_normalization_stats(path: str | Path) -> dict[str, Any]:
    """Reads a fold's normalisation statistics; descriptor values as float32 arrays."""
    with Path(path).open() as f:
        stats = json.load(f)
    if "descriptor_mean" in stats:
        stats["descriptor_mean"] = np.array(stats["descriptor_mean"], dtype=np.float32)
        stats["descriptor_std"] = np.array(stats["descriptor_std"], dtype=np.float32)
        stats["descriptor_binary_mask"] = np.array(
            stats["descriptor_binary_mask"], dtype=bool
        )
    return stats
