import json
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:

    def __init__(self, run_dir: Path):
        self.writer = SummaryWriter(
            log_dir=str(run_dir / "tensorboard")
        )
        self.last_epoch = 0

    def log_config(self, config: dict):
        self.writer.add_text(
            "experiment/config",
            json.dumps(config, indent=4),
            0
        )
        self.writer.flush()

    def on_fit_epoch_end(self, trainer):
        epoch = trainer.epoch + 1

        if epoch <= self.last_epoch:
            return

        train_losses = trainer.label_loss_items(
            trainer.tloss,
            prefix="train"
        )

        metrics = {
            **train_losses,
            **trainer.metrics,
            **trainer.lr
        }

        for name, value in metrics.items():
            self.writer.add_scalar(
                name,
                float(value),
                epoch
            )

        self.last_epoch = epoch
        self.writer.flush()

    def close(self):
        self.writer.close()