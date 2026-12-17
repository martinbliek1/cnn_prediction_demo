#!/usr/bin/env python

"""Generates Lennard-Jones energy grids (.npy) for a set of structures.

The requested structures are the names in the first column of
data/dcoeff/data_diffusion_<gas>.csv, or those of a structure list given with --json.
Grids already in data/voxel/<gas>/<grid_size>/raw/ are skipped, so the script can be
rerun to fill in missing structures. --shard_index/--num_shards split the work across
parallel instances.
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from moxel.utils import voxels_from_files

# Lennard-Jones parameters of the guest atom from UFF (epsilon in K, sigma in Å)
PARAMS = {
    "xe": {"epsilon": 167.068885122, "sigma": 3.92352},
    "kr": {"epsilon": 110.708297370, "sigma": 3.68921},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate voxel files")
    parser.add_argument(
        "--gas", required=True, choices=list(PARAMS.keys()), help="Gas type"
    )
    parser.add_argument(
        "--grid_size",
        type=int,
        required=True,
        help="Grid points per side (base and fusion models: 25, 35, 45 or 55; "
        "max-pool models: any size from 16)",
    )
    parser.add_argument(
        "--cif_dir",
        default="data/cif/sample/raw",
        help="Folder of the CIFs, relative to the repo root (default: "
        "data/cif/sample/raw)",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Structure list in data/structure_lists/<gas>/ (default: every structure "
        "of data/dcoeff/data_diffusion_<gas>.csv)",
    )
    parser.add_argument(
        "--n_jobs", type=int, default=8, help="Number of parallel jobs (default 8)"
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=0,
        help="This shard's index (0-based), for running multiple instances "
        "in parallel across disjoint subsets of structures",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Total number of shards; each instance must use the same value "
        "with a distinct --shard_index",
    )
    args = parser.parse_args()
    if not (0 <= args.shard_index < args.num_shards):
        parser.error(f"--shard_index must be in [0, {args.num_shards})")
    return args


def generate_grids(
    cif_paths: list[Path], grid_dir: Path, args: argparse.Namespace
) -> int:
    """Writes the grids of cif_paths to grid_dir/raw and returns how many were added."""
    # One tmp dir per shard so parallel shards don't collide
    tmp_dir = grid_dir / f"_tmp_{args.grid_size}_shard{args.shard_index}"
    # moxel creates the folder itself and fails on one left by an interrupted run
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)

    n_generated = 0
    try:
        voxels_from_files(
            cif_paths,
            grid_size=args.grid_size,
            epsilon=PARAMS[args.gas]["epsilon"],
            sigma=PARAMS[args.gas]["sigma"],
            out_pathname=tmp_dir,
            n_jobs=args.n_jobs,
        )
        for grid in tmp_dir.glob("*.npy"):
            target = grid_dir / "raw" / grid.name
            if not target.exists():
                grid.rename(target)
                n_generated += 1
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
    return n_generated


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"
    cif_dir = project_root / args.cif_dir
    grid_dir = data_dir / "voxel" / args.gas / str(args.grid_size)
    raw_dir = grid_dir / "raw"

    if args.json:
        source = data_dir / "structure_lists" / args.gas / args.json
        requested = set(json.loads(source.read_text())["names"])
    else:
        source = data_dir / "dcoeff" / f"data_diffusion_{args.gas}.csv"
        requested = set(pd.read_csv(source).iloc[:, 0].astype(str))

    # The diffusion CSV can hold structures whose CIF is not on disk; they are reported
    # below. A structure list names exactly what is wanted, so there it is an error.
    no_cif = sorted(requested - {p.stem for p in cif_dir.glob("*.cif")})
    if args.json and no_cif:
        raise FileNotFoundError(
            f"{len(no_cif)} structure(s) of {args.json} have no CIF in {cif_dir}, "
            f"e.g. {no_cif[:5]}"
        )

    raw_dir.mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in raw_dir.glob("*.npy")}
    # Sorted before slicing so that every shard computes the same assignment
    to_process = sorted(requested - set(no_cif) - done)[
        args.shard_index :: args.num_shards
    ]
    n_generated = 0
    if to_process:
        n_generated = generate_grids(
            [cif_dir / f"{name}.cif" for name in to_process], grid_dir, args
        )

    without_grid = sorted(requested - {p.stem for p in raw_dir.glob("*.npy")})
    shard = (
        f" (shard {args.shard_index} of {args.num_shards})"
        if args.num_shards > 1
        else ""
    )
    print(
        f"{args.gas}, grid {args.grid_size}: {len(requested)} structures requested by "
        f"{source.name}, {len(requested & done)} already had a grid"
    )
    print(
        f"Generated {n_generated} of {len(to_process)} grids{shard} in "
        f"{raw_dir.relative_to(project_root)}"
    )
    print(
        f"Requested structures without a grid: {len(without_grid)}, of which "
        f"{len(no_cif)} have no CIF in {cif_dir.relative_to(project_root)}"
    )
    for name in without_grid[:5]:
        print(f"  {name}")
    if len(without_grid) > 5:
        print(f"  ... and {len(without_grid) - 5} more")


if __name__ == "__main__":
    main()
