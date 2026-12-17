"""Descriptor sets for fusion models: names, files, and which columns are binary flags.

Each set is one CSV, data/descriptors/<gas>/<file>.csv, with col 0 = structure name and
cols 1: = descriptors. Targets always come from data/dcoeff/data_diffusion_<gas>.csv.
"""

# No torch imports here: the prepare scripts and the xgboost env import this module.
from pathlib import Path

import numpy as np
import pandas as pd

DESCRIPTOR_SETS = {"poro": "porosity", "ene": "energy", "poro+ene": "porosity+energy"}
# Tokens of the run folder names, the model names of the paper (cnn-p+e, xgb-p)
SHORT_NAMES = {"poro": "p", "ene": "e", "poro+ene": "p+e"}


def descriptor_csv_path(data_dir: str | Path, descriptor_type: str, gas: str) -> str:
    """Returns the CSV path of a descriptor set for one gas."""
    if descriptor_type not in DESCRIPTOR_SETS:
        raise ValueError(
            f"Unknown descriptor type {descriptor_type!r}; expected one of "
            f"{list(DESCRIPTOR_SETS)}"
        )
    csv_name = f"{DESCRIPTOR_SETS[descriptor_type]}.csv"
    return str(Path(data_dir) / "descriptors" / gas / csv_name)


def binary_descriptor_mask(df: pd.DataFrame) -> np.ndarray:
    """True for the boolean descriptor columns (cols 1:), which are not z-scored."""
    return np.array([df[col].dtype == bool for col in df.columns[1:]])
