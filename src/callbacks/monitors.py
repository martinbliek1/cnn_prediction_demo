"""Lightning callback that prints epoch timings during training."""

import time
from datetime import datetime

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback


class EpochLogger(Callback):
    """Prints epoch timings every `interval` epochs."""

    def __init__(self, interval: int = 10) -> None:
        super().__init__()
        self.interval = interval
        self.start_time = None
        self.last_time = None

    def _fmt_time(self, seconds: float) -> str:
        m, s = divmod(int(seconds), 60)
        if m == 0:
            return f"{s:>2d}s"
        return f"{m}m{s:02d}s"

    def on_train_start(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        self.start_time = time.time()
        self.last_time = self.start_time
        print(f"    {'Epoch':>8} | {'Δt':>8} | {'Total':>8} | {'Clock':>8}")

    def on_train_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        current_epoch = trainer.current_epoch + 1
        if current_epoch % self.interval == 0 or current_epoch == trainer.max_epochs:
            now = time.time()
            delta = now - self.last_time
            total = now - self.start_time
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(
                f"{current_epoch:>8}/{trainer.max_epochs:<3} | "
                f"{self._fmt_time(delta):>8} | {self._fmt_time(total):>8} | "
                f"{timestamp:>8}"
            )
            self.last_time = now
