# cnn_prediction_demo

This repository is a demonstration of the publication "3D Convolutional Neural Networks to Predict Guest Diffusion in Metal-Organic Frameworks" by M. Bliek, W. Xu, A. Hardiagon and F.-X. Coudert (ChemRxiv preprint: https://doi.org/10.26434/chemrxiv.15006565/v1).

The article proposes a new database of diffusion coefficients, along with the MD method used to generate them and a workflow to predict the self-diffusion coefficients of krypton and xenon in MOFs, from a grid of the guest-framework potential energy surface (PES), and using a 3D convolutional neural network (CNN).

This demo only illustrates the workflow for the CNN training, and runs its steps on 200 public structures from CoRE MOF 2024: grid generation from the CIF files, CNN training, out-of-fold prediction. We also included the training of the descriptor-based model XGBoost to compare with. 
If you use this code, please cite the publication above.


The data and code of the whole paper (including the MD simulations and the energy barriers) are on Zenodo (see [Data and code of the paper](#data-and-code-of-the-paper-zenodo)).

## Installation

```
git clone https://github.com/martinbliek1/cnn_prediction_demo.git
cd cnn_prediction_demo
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins `torch` 2.8.0, the version the paper's models were trained with. If the default PyPI build does not match your machine (CUDA version, macOS, Windows), install `torch` and `torchvision` 0.23.0 from the PyTorch index that does.

## Demo

The example structures are listed in `data/structure_lists/kr/sample.json` (the same list is in `xe/`) and available in `data/cif/sample/raw/`. They are public structures of the CoRE MOF 2024 SI release that are in both the Kr and the Xe datasets from our paper. This demo will use Kr for its example, but everything runs on Xe similarly. On a laptop CPU (4 threads) it takes about 20 minutes in total: 10 for generating the grids, 10 for training.

**1. Energy grids** 

Compute the 25 x 25 x 25 Kr energy grid of each structure, with 4 parallel workers.

```
python src/generate_voxel/generate_voxels.py --gas kr --grid_size 25 --cif_dir data/cif/sample/raw --json sample.json --n_jobs 4
```

**2. Training** 

Split the 200 structures into 5 folds, train each fold for 50 epochs, then summarize their results. The command returns when training is done.

```
python src/experiment/prepare_experiment.py --architecture base --gas kr --grid_size 25 --json sample.json --lr 0.001 --dropout 0.4 --batch_size 16 --epochs 50 --n_folds 5 --run
```

Training stops if the terminal is closed. To keep it running in the background, start the same command with `nohup` (Linux and macOS) and follow `run.log`:

```
nohup python src/experiment/prepare_experiment.py --architecture base --gas kr --grid_size 25 --json sample.json --lr 0.001 --dropout 0.4 --batch_size 16 --epochs 50 --n_folds 5 --run > run.log 2>&1 &
```

**3. Out-of-fold predictions** 

Predict each structure with the model of the fold it was not trained on, and compute the metrics over all structures.

```
python src/predict/predict_kfold.py --experiment_dir experiments/kr/cnn/25/cnn-base
```

**4. Descriptor baseline** 

Train XGBoost with the porosity and energy descriptors, on the same folds.

```
python src/xgboost_baseline/train_xgboost_kfold.py --gas kr --descriptor_type poro+ene --fold_splits experiments/kr/cnn/25/cnn-base/fold_splits.json --output_dir "experiments/{gas}/xgb"
```

XGBoost writes its out-of-fold predictions itself, in `experiments/kr/xgb/xgb-p+e/prediction/`: there is no separate prediction step.

**5. Expected results** 

Expected out-of-fold results (last digits may vary between machines):

| Model | MAE (log10 D) | RMSE | R2 |
|---|---|---|---|
| CNN (`base`, grid 25) | 0.21 | 0.32 | 0.41 |
| XGBoost (`poro+ene`) | 0.19 | 0.26 | 0.61 |

**Bonus: single structure prediction**

In addition to the scripts used in our work, we include a prediction script for a single structure, e.g. for predicting for Kr using the CNN-base model trained on grids of size 25x25x25:

```
python src/predict/predict_structure.py --experiment_dir experiments/kr/cnn/25/cnn-base --name "<name>"
```

To use it, you must first generate a grid using `generate_voxels.py`, which needs four arguments:
- `--gas`: the gas for which to calculate the PES,
- `--grid_size`: the size of the grid to use,
- `--cif_dir`: the directory containing the structure CIF file,
- `--json`: the json filename listing the structure to voxelize (with format `{"names": ["<name>"]}`), which must be placed in `data/structure_lists/<gas>/`.

(When referring to structure names, we mean their coreid e.g. MOF-5 -> "1999[Zn][pcu]3[ASR]1", but you can use any name as long as it is consistent with the CIF file.)

## Data and code of the paper (Zenodo)

This demo holds the data of its 200 structures only. The folder `cnn_prediction` of the Zenodo deposit (https://doi.org/10.5281/zenodo.21539125) holds the full data, including filtered final datasets lists, excluded structures lists, diffusion coefficients before and after filtering, and all trained models mentioned in the publication; and associated code.

The deposit also holds the data and code for each of the other parts of the work:
- `md_simulation/`: the MD workflow that produced the new database of Kr and Xe self-diffusion coefficients (LAMMPS input generation, mean squared displacement analysis), with example simulation results;
- `energy_barriers/`: the energy barriers and adsorption enthalpies computed with FaEB;
- `xgb_prediction/`: the descriptor datasets and XGBoost models.

## Where results land

| File | Content |
|---|---|
| `experiments/<gas>/cnn/<grid>/<model>/kfold_results.json` | mean +/- std over the folds, train and validation, at each fold's best epoch |
| `experiments/<gas>/cnn/<grid>/<model>/prediction/metrics_oof.json` | out-of-fold metrics over all structures (the paper's numbers) |
| `experiments/<gas>/cnn/<grid>/<model>/prediction/predictions_oof.csv` | one row per structure: true and predicted log10 D, fold |
| `experiments/<gas>/xgb/<model>/prediction/` | the same two files for the XGBoost baseline |

`<model>` is the model's name in the paper: `cnn-base` for `--architecture base`, `xgb-p+e` for XGBoost with `--descriptor_type poro+ene`. The settings of a run are in its `experiment_config.json`.

## Licence

The code is released under the MIT licence (see `LICENSE`). `src/generate_voxel/moxel/` is a copy of moxel by A. P. Sarikas (https://github.com/adosar/moxel), distributed under its own GPL-3.0 licence.
