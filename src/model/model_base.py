"""Base architecture (RetNet): energy grid only, for the supported grid sizes."""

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


class RetNet(nn.Module):
    """3D CNN on the energy grid, for the grid sizes in its lookup table."""

    def __init__(
        self, n_outputs: int = 1, dropout_rate: float = 0, grid_size: int = 0
    ) -> None:
        super().__init__()
        self.n_outputs = n_outputs
        self.dropout_rate = dropout_rate
        self.grid_size = int(grid_size)

        # Spatial size left after the conv blocks, per input grid size
        grid_to_n = {
            25: 3,
            35: 5,
            45: 8,
            55: 10,
        }

        if self.grid_size not in grid_to_n:
            raise ValueError(
                f"grid_size must be one of {list(grid_to_n.keys())}; got "
                f"{self.grid_size}"
            )

        n = grid_to_n[self.grid_size]

        self.conv1 = nn.Sequential(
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
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(in_channels=12, out_channels=24, kernel_size=3, bias=False),
            nn.BatchNorm3d(num_features=24),
            nn.LeakyReLU(),
        )

        self.max1 = nn.MaxPool3d(kernel_size=2)

        self.conv3 = nn.Sequential(
            nn.Conv3d(in_channels=24, out_channels=32, kernel_size=2, bias=False),
            nn.BatchNorm3d(num_features=32),
            nn.LeakyReLU(),
        )

        self.max2 = nn.MaxPool3d(kernel_size=2)

        self.conv4 = nn.Sequential(
            nn.Conv3d(in_channels=32, out_channels=64, kernel_size=2, bias=False),
            nn.BatchNorm3d(num_features=64),
            nn.LeakyReLU(),
        )
        self.conv5 = nn.Sequential(
            nn.Conv3d(in_channels=64, out_channels=120, kernel_size=2, bias=False),
            nn.BatchNorm3d(num_features=120),
            nn.LeakyReLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(1),
            nn.Dropout(self.dropout_rate),
            nn.Linear(n * n * n * 120, 84, bias=False),
            nn.BatchNorm1d(num_features=84),
            nn.LeakyReLU(),
            nn.Linear(84, 20, bias=False),
            nn.BatchNorm1d(num_features=20),
            nn.LeakyReLU(),
            nn.Linear(20, self.n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.max1(x)
        x = self.conv3(x)
        x = self.max2(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.fc(x)

        return x


class RetNetLit(L.LightningModule):
    def __init__(
        self,
        n_outputs: int = 1,
        dropout_rate: float = 0,
        lr: float = 1e-3,
        grid_size: int = 0,
        batch_size: int = 0,
    ) -> None:
        super().__init__()

        self.model = RetNet(
            n_outputs=n_outputs, dropout_rate=dropout_rate, grid_size=grid_size
        )
        self.lr = lr
        self.batch_size = batch_size

        self.loss = nn.MSELoss()
        self.metric = r2_score

        # Per-step predictions, concatenated at epoch end for the metrics
        self.train_step_preds = []
        self.train_step_targets = []

        self.val_step_preds = []
        self.val_step_targets = []

        self.test_step_preds = []
        self.test_step_targets = []

        self.predict_step_preds = []

        # Train metrics are logged together with val metrics: one CSV row per epoch
        self._cached_train_metrics = None

        self.save_hyperparameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        assert self.training

        x, y = batch
        y_pred = self.model(x)

        loss = self.loss(input=y_pred, target=y)

        # Train metrics come from a second forward pass in eval mode (BatchNorm running
        # statistics, no dropout), so they are comparable with the val metrics.
        self.eval()
        with torch.no_grad():
            preds = self(x)
        self.train()

        self.train_step_preds.append(preds.detach())
        self.train_step_targets.append(y)

        return loss

    def on_train_epoch_end(self) -> None:
        if not self.train_step_preds:
            return

        preds = torch.cat(self.train_step_preds)
        targets = torch.cat(self.train_step_targets)

        train_r2 = r2_score(preds=preds, target=targets)
        train_mae = mae(preds=preds, target=targets)
        train_mse = mse(preds=preds, target=targets)
        train_rmse = (
            torch.sqrt(train_mse)
            if isinstance(train_mse, torch.Tensor)
            else train_mse**0.5
        )

        # Logged in on_validation_epoch_end, together with the val metrics
        self._cached_train_metrics = {
            "R2": train_r2,
            "MAE": train_mae,
            "MSE": train_mse,
            "RMSE": train_rmse,
        }

        self.train_step_preds.clear()
        self.train_step_targets.clear()

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        assert not self.training

        x, y = batch
        y_pred = self(x)

        self.val_step_preds.append(y_pred)
        self.val_step_targets.append(y)

    def on_validation_epoch_end(self) -> None:
        if not self.val_step_preds:
            return

        preds = torch.cat(self.val_step_preds)
        targets = torch.cat(self.val_step_targets)

        val_r2 = r2_score(preds=preds, target=targets)
        val_mae = mae(preds=preds, target=targets)
        val_mse = mse(preds=preds, target=targets)
        val_rmse = (
            torch.sqrt(val_mse) if isinstance(val_mse, torch.Tensor) else val_mse**0.5
        )

        # NaNs keep the CSV columns consistent when no train metrics are cached
        if self._cached_train_metrics is None:
            nan = torch.tensor(float("nan"))
            train_metrics = {"R2": nan, "MAE": nan, "MSE": nan, "RMSE": nan}
        else:
            train_metrics = self._cached_train_metrics

        # One log call, so CSVLogger writes one row per epoch
        combined_log = {
            "train_R2": train_metrics["R2"],
            "train_MAE": train_metrics["MAE"],
            "train_MSE": train_metrics["MSE"],
            "train_RMSE": train_metrics["RMSE"],
            "val_R2": val_r2,
            "val_MAE": val_mae,
            "val_MSE": val_mse,
            "val_RMSE": val_rmse,
        }
        self.log_dict(
            combined_log, on_step=False, on_epoch=True, batch_size=self.batch_size
        )

        self.val_step_preds.clear()
        self.val_step_targets.clear()
        self._cached_train_metrics = None

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> None:
        assert not self.training

        x, y = batch
        y_pred = self(x)

        self.test_step_preds.append(y_pred)
        self.test_step_targets.append(y)

    def on_test_epoch_end(self) -> None:
        if not self.test_step_preds:
            return

        preds = torch.cat(self.test_step_preds)
        targets = torch.cat(self.test_step_targets)

        test_r2 = r2_score(preds=preds, target=targets)
        test_mae = mae(preds=preds, target=targets)
        test_mse = mse(preds=preds, target=targets)

        metrics = {
            "R2": test_r2,
            "MAE": test_mae,
            "MSE": test_mse,
        }

        self.log_dict(metrics)

        self.test_step_preds.clear()
        self.test_step_targets.clear()

    def predict_step(
        self, batch: tuple[torch.Tensor, torch.Tensor] | torch.Tensor, batch_idx: int
    ) -> torch.Tensor:
        assert not self.training

        if isinstance(batch, (tuple, list)):  # with targets
            x, y = batch
        else:
            x = batch  # without targets

        y_pred = self(x)
        self.predict_step_preds.append(y_pred)

        return y_pred

    def on_predict_epoch_end(self) -> torch.Tensor:
        preds = torch.cat(self.predict_step_preds)

        self.predict_step_preds.clear()

        return preds

    def configure_optimizers(self) -> torch.optim.Optimizer:
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        return optimizer
