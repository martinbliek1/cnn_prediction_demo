"""Fusion architecture (grid plus tabular descriptors), for the supported grid sizes."""

import lightning as L
import torch
import torch.nn as nn
from torchmetrics.functional import (
    mean_absolute_error as mae,
)
from torchmetrics.functional import (
    mean_squared_error as mse,
)
from torchmetrics.functional import (
    r2_score,
)


class RetNetAdaptiveFusion(nn.Module):
    """3D CNN with late fusion of tabular descriptors at the 84- or 20-wide layer."""

    def __init__(
        self,
        n_outputs: int = 1,
        dropout_rate: float = 0.0,
        grid_size: int = 0,
        n_descriptors: int = 0,
        injection_point: int = 20,
    ) -> None:
        super().__init__()
        self.n_outputs = n_outputs
        self.dropout_rate = dropout_rate
        self.grid_size = int(grid_size)
        self.n_descriptors = n_descriptors
        self.injection_point = injection_point

        # Spatial size left after the conv blocks, per input grid size
        grid_to_n = {25: 3, 35: 5, 45: 8, 55: 10}

        if self.grid_size not in grid_to_n:
            raise ValueError(
                f"grid_size must be one of {list(grid_to_n.keys())}; got "
                f"{self.grid_size}"
            )

        if self.injection_point not in [20, 84]:
            raise ValueError(
                f"injection_point must be 20 or 84; got {self.injection_point}"
            )

        n = grid_to_n[self.grid_size]

        # Convolutional blocks
        self.conv_blocks = nn.Sequential(
            nn.Conv3d(
                in_channels=1,
                out_channels=12,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
                bias=False,
            ),
            nn.BatchNorm3d(num_features=12),
            nn.LeakyReLU(),
            nn.Conv3d(in_channels=12, out_channels=24, kernel_size=3, bias=False),
            nn.BatchNorm3d(num_features=24),
            nn.LeakyReLU(),
            nn.MaxPool3d(kernel_size=2),
            nn.Conv3d(in_channels=24, out_channels=32, kernel_size=2, bias=False),
            nn.BatchNorm3d(num_features=32),
            nn.LeakyReLU(),
            nn.MaxPool3d(kernel_size=2),
            nn.Conv3d(in_channels=32, out_channels=64, kernel_size=2, bias=False),
            nn.BatchNorm3d(num_features=64),
            nn.LeakyReLU(),
            nn.Conv3d(in_channels=64, out_channels=120, kernel_size=2, bias=False),
            nn.BatchNorm3d(num_features=120),
            nn.LeakyReLU(),
        )

        # Dense layers, split at the injection point
        if self.injection_point == 20:
            # Grid features reduced to 20 before fusion
            self.fc_grid = nn.Sequential(
                nn.Flatten(1),
                nn.Dropout(self.dropout_rate),
                nn.Linear(n * n * n * 120, 84, bias=False),
                nn.BatchNorm1d(num_features=84),
                nn.LeakyReLU(),
                nn.Linear(84, 20, bias=False),
                nn.BatchNorm1d(num_features=20),
                nn.LeakyReLU(),
            )
            # One linear layer on the fused 20 + N vector
            self.fc_fused = nn.Sequential(
                nn.Linear(20 + self.n_descriptors, self.n_outputs)
            )

        elif self.injection_point == 84:
            # Grid features reduced to 84 before fusion
            self.fc_grid = nn.Sequential(
                nn.Flatten(1),
                nn.Dropout(self.dropout_rate),
                nn.Linear(n * n * n * 120, 84, bias=False),
                nn.BatchNorm1d(num_features=84),
                nn.LeakyReLU(),
            )
            # The fused 84 + N vector goes through a 20-wide layer, so grid and
            # descriptors can interact
            self.fc_fused = nn.Sequential(
                nn.Linear(84 + self.n_descriptors, 20, bias=False),
                nn.BatchNorm1d(num_features=20),
                nn.LeakyReLU(),
                nn.Linear(20, self.n_outputs),
            )

    def forward(
        self, x_grid: torch.Tensor, x_descriptors: torch.Tensor
    ) -> torch.Tensor:
        grid_features = self.conv_blocks(x_grid)
        grid_reduced = self.fc_grid(grid_features)

        fused_features = torch.cat([grid_reduced, x_descriptors], dim=1)

        out = self.fc_fused(fused_features)
        return out


class RetNetLitAdaptiveFusion(L.LightningModule):
    def __init__(
        self,
        n_outputs: int = 1,
        dropout_rate: float = 0.0,
        lr: float = 1e-3,
        grid_size: int = 0,
        batch_size: int = 0,
        n_descriptors: int = 0,
        injection_point: int = 20,
    ) -> None:
        super().__init__()

        self.model = RetNetAdaptiveFusion(
            n_outputs=n_outputs,
            dropout_rate=dropout_rate,
            grid_size=grid_size,
            n_descriptors=n_descriptors,
            injection_point=injection_point,
        )

        self.lr = lr
        self.batch_size = batch_size
        self.loss = nn.MSELoss()

        self.train_step_preds: list[torch.Tensor] = []
        self.train_step_targets: list[torch.Tensor] = []
        self.val_step_preds: list[torch.Tensor] = []
        self.val_step_targets: list[torch.Tensor] = []
        self.test_step_preds: list[torch.Tensor] = []
        self.test_step_targets: list[torch.Tensor] = []
        self.predict_step_preds: list[torch.Tensor] = []

        # Train metrics are logged together with val metrics: one CSV row per epoch
        self._cached_train_metrics: dict[str, torch.Tensor] | None = None
        self.save_hyperparameters()

    def forward(
        self, x_grid: torch.Tensor, x_descriptors: torch.Tensor
    ) -> torch.Tensor:
        return self.model(x_grid, x_descriptors)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        x_grid, x_descriptors, y = batch
        y_pred = self(x_grid, x_descriptors)
        loss = self.loss(input=y_pred, target=y)

        self.train_step_preds.append(y_pred.detach())
        self.train_step_targets.append(y)

        return loss

    def on_train_epoch_end(self) -> None:
        if not self.train_step_preds:
            return

        preds = torch.cat(self.train_step_preds)
        targets = torch.cat(self.train_step_targets)

        train_mse = mse(preds=preds, target=targets)

        self._cached_train_metrics = {
            "R2": r2_score(preds=preds, target=targets),
            "MAE": mae(preds=preds, target=targets),
            "MSE": train_mse,
            "RMSE": torch.sqrt(train_mse)
            if isinstance(train_mse, torch.Tensor)
            else train_mse**0.5,
        }

        self.train_step_preds.clear()
        self.train_step_targets.clear()

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        x_grid, x_descriptors, y = batch
        y_pred = self(x_grid, x_descriptors)

        self.val_step_preds.append(y_pred)
        self.val_step_targets.append(y)

    def on_validation_epoch_end(self) -> None:
        if not self.val_step_preds:
            return

        preds = torch.cat(self.val_step_preds)
        targets = torch.cat(self.val_step_targets)
        val_mse = mse(preds=preds, target=targets)

        train_metrics = self._cached_train_metrics or {
            "R2": torch.tensor(float("nan")),
            "MAE": torch.tensor(float("nan")),
            "MSE": torch.tensor(float("nan")),
            "RMSE": torch.tensor(float("nan")),
        }

        # One log call, so CSVLogger writes one row per epoch
        combined_log = {
            "train_R2": train_metrics["R2"],
            "train_MAE": train_metrics["MAE"],
            "train_MSE": train_metrics["MSE"],
            "train_RMSE": train_metrics["RMSE"],
            "val_R2": r2_score(preds=preds, target=targets),
            "val_MAE": mae(preds=preds, target=targets),
            "val_MSE": val_mse,
            "val_RMSE": torch.sqrt(val_mse)
            if isinstance(val_mse, torch.Tensor)
            else val_mse**0.5,
        }

        self.log_dict(
            combined_log, on_step=False, on_epoch=True, batch_size=self.batch_size
        )

        self.val_step_preds.clear()
        self.val_step_targets.clear()
        self._cached_train_metrics = None

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        x_grid, x_descriptors, y = batch
        y_pred = self(x_grid, x_descriptors)
        self.test_step_preds.append(y_pred)
        self.test_step_targets.append(y)

    def on_test_epoch_end(self) -> None:
        if not self.test_step_preds:
            return

        preds = torch.cat(self.test_step_preds)
        targets = torch.cat(self.test_step_targets)

        metrics = {
            "R2": r2_score(preds=preds, target=targets),
            "MAE": mae(preds=preds, target=targets),
            "MSE": mse(preds=preds, target=targets),
        }

        self.log_dict(metrics)
        self.test_step_preds.clear()
        self.test_step_targets.clear()

    def predict_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        if len(batch) == 3:
            x_grid, x_descriptors, y = batch
        else:
            x_grid, x_descriptors = batch

        y_pred = self(x_grid, x_descriptors)
        self.predict_step_preds.append(y_pred)
        return y_pred

    def on_predict_epoch_end(self) -> torch.Tensor:
        preds = torch.cat(self.predict_step_preds)
        self.predict_step_preds.clear()
        return preds

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.model.parameters(), lr=self.lr)
