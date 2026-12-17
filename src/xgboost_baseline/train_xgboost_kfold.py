#!/usr/bin/env python
"""Descriptor-only XGBoost baseline, K-fold with out-of-fold predictions like the CNNs.

Uses the CNN experiments' fold_splits.json, so every structure is predicted by the model
of the fold that never saw it, on the same folds as the CNNs (paired comparison).
Inputs are the fusion descriptor sets (data/descriptors/<gas>/<set>.csv) and targets are
log10 D from data/dcoeff/data_diffusion_<gas>.csv, the same as for the fusion CNNs.
Hyperparameters come from xgboost_hyperparameters.json next to this script (not
re-searched).

Usage: python src/xgboost_baseline/train_xgboost_kfold.py --gas kr xe \
           --fold_splits experiments/{gas}/cnn/55/cnn-base/fold_splits.json

Output per gas and descriptor set, <output_dir>/xgb-<set>/ (default
experiments/<gas>/xgb/xgb-<set>/, e.g. xgb-p+e):
  experiment_config.json        inputs, hyperparameters, fold source, versions
  fold_<N>/model.json           fitted model of fold N
  prediction/predictions_oof.csv  structure_name, real_logD, pred_logD, source_fold
  prediction/metrics_oof.json     same keys as the CNNs', plus per-fold MAE
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from descriptor_sets import (  # noqa: E402
    DESCRIPTOR_SETS,
    SHORT_NAMES,
    descriptor_csv_path,
)
from my_utils import load_target_log10  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
HYPERPARAMETERS_JSON = Path(__file__).resolve().parent / "xgboost_hyperparameters.json"
DEFAULT_OUTPUT = "experiments/{gas}/xgb"
RANDOM_STATE = 123  # the seed of the hyperparameter search


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--gas", nargs="+", choices=["kr", "xe"], required=True, help="Gas or gases"
    )
    parser.add_argument(
        "--descriptor_type",
        nargs="+",
        choices=list(DESCRIPTOR_SETS),
        default=list(DESCRIPTOR_SETS),
        help="Default: all sets",
    )
    parser.add_argument(
        "--fold_splits",
        required=True,
        help="fold_splits.json of a CNN run to reuse, relative to the repo root; {gas} "
        "is filled in, e.g. experiments/{gas}/cnn/55/cnn-base/fold_splits.json",
    )
    parser.add_argument(
        "--output_dir",
        default=DEFAULT_OUTPUT,
        help="Output folder, relative to the repo root, one subfolder per descriptor "
        f"set (xgb-<set>); {{gas}} is filled in. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--n_jobs", type=int, default=-1, help="XGBoost threads (default: all cores)"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing output folder"
    )
    return parser.parse_args()


def load_descriptors(gas: str, descriptor_type: str) -> pd.DataFrame:
    """Returns the descriptor table by structure name, boolean flags as 0/1."""
    df = pd.read_csv(descriptor_csv_path(DATA_DIR, descriptor_type, gas))
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str)
    return df.astype(float)


def hyperparameters(gas: str, descriptor_type: str) -> tuple[dict[str, Any], str]:
    """Returns the hyperparameters of a set and the set they were tuned on."""
    table = json.loads(HYPERPARAMETERS_JSON.read_text())
    source = table["_borrowed"].get(descriptor_type, descriptor_type)
    return table[gas][source], source


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Returns the out-of-fold metrics, with the same keys as the CNNs'."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "OOF_R2": float(r2_score(y_true, y_pred)),
        "OOF_MAE": float(mean_absolute_error(y_true, y_pred)),
        "OOF_MSE": float(mse),
        "OOF_RMSE": float(np.sqrt(mse)),
        "Total_Samples": int(len(y_true)),
    }


def run(gas: str, descriptor_type: str, args: argparse.Namespace) -> None:
    """Trains one model per fold and writes the out-of-fold predictions."""
    out_dir = (
        PROJECT_ROOT
        / args.output_dir.format(gas=gas)
        / f"xgb-{SHORT_NAMES[descriptor_type]}"
    )
    if out_dir.exists() and not args.overwrite:
        sys.exit(f"ERROR: {out_dir} exists; move it away or pass --overwrite")

    split_file = PROJECT_ROOT / args.fold_splits.format(gas=gas)
    if not split_file.exists():
        sys.exit(f"ERROR: {split_file} not found; point --fold_splits to a CNN run")
    splits = json.loads(split_file.read_text())
    folds = sorted(
        (k for k in splits if k.startswith("fold_")), key=lambda k: int(k.split("_")[1])
    )

    targets = load_target_log10(DATA_DIR / "dcoeff" / f"data_diffusion_{gas}.csv")
    X_all = load_descriptors(gas, descriptor_type)
    params, params_source = hyperparameters(gas, descriptor_type)

    # Every validation name must have a target and descriptors, and each structure must
    # be validated once.
    val_names = [n for k in folds for n in splits[k]["val_names"]]
    missing = [n for n in val_names if n not in targets or n not in X_all.index]
    if missing:
        sys.exit(
            f"ERROR: {len(missing)} structures without target/descriptors, e.g. "
            f"{missing[:3]}"
        )
    # In a K-fold split every training structure is validated in another fold, so the
    # check above covers it; a structure only ever trained on means a malformed split
    train_only = {n for k in folds for n in splits[k]["train_names"]} - set(val_names)
    if train_only:
        sys.exit(
            f"ERROR: {len(train_only)} training structures are in no validation fold"
        )
    stale = sorted(d.name for d in out_dir.glob("fold_*") if d.name not in folds)
    if stale:
        sys.exit(
            f"ERROR: {out_dir} holds folds not in this split ({stale}); move it away"
        )
    if len(val_names) != len(set(val_names)):
        sys.exit("ERROR: a structure appears in more than one validation fold")

    print(
        f"\n=== {gas} / {descriptor_type}: {X_all.shape[1]} descriptors, "
        f"{len(val_names)} structures, "
        f"{len(folds)} folds, hyperparameters from '{params_source}'"
    )
    results, per_fold_mae = [], {}
    for fold_key in folds:
        fold = splits[fold_key]
        if set(fold["train_names"]) & set(fold["val_names"]):
            sys.exit(f"ERROR: {fold_key}: train and validation overlap")
        X_train, X_val = X_all.loc[fold["train_names"]], X_all.loc[fold["val_names"]]
        y_train = np.array([targets[n] for n in fold["train_names"]])
        y_val = np.array([targets[n] for n in fold["val_names"]])

        model = xgb.XGBRegressor(
            **params, random_state=RANDOM_STATE, n_jobs=args.n_jobs
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        fold_dir = out_dir / fold_key
        fold_dir.mkdir(parents=True, exist_ok=True)
        model.save_model(fold_dir / "model.json")

        fold_num = int(fold_key.split("_")[1])
        per_fold_mae[fold_key] = float(mean_absolute_error(y_val, y_pred))
        print(
            f"  {fold_key}: train {len(y_train)}, val {len(y_val)}, MAE "
            f"{per_fold_mae[fold_key]:.4f}"
        )
        results += [
            {
                "structure_name": n,
                "real_logD": t,
                "pred_logD": float(p),
                "source_fold": fold_num,
            }
            for n, t, p in zip(fold["val_names"], y_val, y_pred, strict=True)
        ]

    df = pd.DataFrame(results)
    (out_dir / "prediction").mkdir(exist_ok=True)
    df.to_csv(out_dir / "prediction" / "predictions_oof.csv", index=False)
    summary = metrics(df["real_logD"], df["pred_logD"]) | {"per_fold_MAE": per_fold_mae}
    (out_dir / "prediction" / "metrics_oof.json").write_text(
        json.dumps(summary, indent=4)
    )
    print(
        f"  OOF: MAE {summary['OOF_MAE']:.4f}, RMSE {summary['OOF_RMSE']:.4f}, R2 "
        f"{summary['OOF_R2']:.4f}"
    )

    config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": "xgboost",
        "gas": gas,
        "descriptor_type": descriptor_type,
        "descriptors": list(X_all.columns),
        "descriptor_file": str(
            Path(descriptor_csv_path(DATA_DIR, descriptor_type, gas)).relative_to(
                PROJECT_ROOT
            )
        ),
        "target_file": f"data/dcoeff/data_diffusion_{gas}.csv",
        "fold_splits": args.fold_splits.format(gas=gas),  # as given
        "hyperparameters": params,
        "hyperparameters_from": params_source,
        "random_state": RANDOM_STATE,
        "versions": {
            "xgboost": xgb.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
    }
    (out_dir / "experiment_config.json").write_text(json.dumps(config, indent=4))


def main() -> None:
    args = parse_args()
    for gas in args.gas:
        for descriptor_type in args.descriptor_type:
            run(gas, descriptor_type, args)


if __name__ == "__main__":
    main()
