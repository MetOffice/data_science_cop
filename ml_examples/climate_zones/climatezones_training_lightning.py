#!/usr/bin/env python
"""Train a climate-zone classifier with PyTorch and track runs in MLflow.

This script refactors the original notebook export into a standard Python CLI.
CLI values override matching keys in ``config.json``. Relative paths are
interpreted from the working directory. ML-ready input defaults to the platform
data directory; checkpoints default to ``<exp_dir>/models``.

``--start-epoch-num`` is zero-based. Zero starts with random weights, ignoring
any supplied checkpoint. A positive value resumes an epoch-end Lightning
checkpoint using ``--starting-checkpoint`` and must match its next epoch.
``--num-epochs`` is the number of additional epochs to run, not the total.
Only load checkpoint files from trusted sources.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import sklearn.metrics
import sklearn.preprocessing
import torch
import lightning
import mlflow

@dataclass
class TrainConfig:
    """Runtime training configuration parsed from command-line arguments."""

    config_path: Path
    learning_rate: float
    batch_size: int
    num_epochs: int
    model_output_dir: Path
    exp_dir: Path
    training_data_dir: Path
    resolution: float
    run_name: str
    start_epoch_num: int = 0
    starting_checkpoint: Optional[Path] = None


class ClimateZonesDataset(torch.utils.data.Dataset):
    """PyTorch dataset wrapper for climate-zone tabular data."""

    def __init__(
        self,
        df_ml: pd.DataFrame,
        predictor_features: List[str],
        target_feature: str,
        scaler: sklearn.preprocessing.StandardScaler,
        label_encoder: sklearn.preprocessing.LabelEncoder,
    ) -> None:
        self._df_ml = df_ml.reset_index(drop=True)

        x_scaled = scaler.transform(self._df_ml[predictor_features])
        y_encoded = label_encoder.transform(self._df_ml[target_feature])

        self.x = torch.tensor(x_scaled, dtype=torch.float32)
        self.y = torch.tensor(y_encoded, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class ClimateZoneClassifier(lightning.LightningModule):
    def __init__(self,
                 input_dim: int,
                 num_classes: int,
                 loss_function,
                 learning_rate: float,
                 ):
        super().__init__()
        self._create_model(input_dim, num_classes)
        self._loss_fn = loss_function
        self._learning_rate = learning_rate

    def _create_model(self, input_dim: int, num_classes: int):
        self._model = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 60),
            torch.nn.ReLU(),
            torch.nn.Linear(60, 60),
            torch.nn.ReLU(),
            torch.nn.Linear(60, 60),
            torch.nn.ReLU(),
            torch.nn.Linear(60, num_classes),
            # torch.nn.Sigmoid(),
            torch.nn.Softmax(dim=-1),
        )

    def forward(self, x):
        x = self._model(x)
        return x

    # def forward(self, inputs, target):
    #     return self._model(inputs, target)

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        batch_train_loss = self._loss_fn(y_pred, y)
        self.log('train_loss', batch_train_loss)
        return batch_train_loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        batch_val_loss = self._loss_fn(y_pred, y)
        self.log('val_loss', batch_val_loss)

    def test_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        batch_test_loss = self._loss_fn(y_pred, y)
        self.log('test_loss', batch_test_loss)

    def predict_step(self, batch, batch_idx):
        x, y = batch
        y_pred = self(x)
        return y_pred

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(),
                                     self._learning_rate
                                     )
        return optimizer


def parse_args(argv: Optional[List[str]] = None) -> TrainConfig:
    """Parse training arguments, using config.json for omitted values."""
    parser = argparse.ArgumentParser(description="Train climate-zone PyTorch model")
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path(__file__).with_name("config.json"),
        help="Path to the JSON config file",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Optimizer learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=None,
        help="Number of epochs to run in this invocation",
    )
    parser.add_argument(
        "--start-epoch-num", type=int,
        help="Zero-based first epoch; 0 starts from random weights (default: config or 0)",
    )
    parser.add_argument(
        "--starting-checkpoint", type=Path,
        help="Trusted Lightning checkpoint to resume when start epoch is positive",
    )

    parser.add_argument(
        "--model-output-dir",
        type=Path,
        default=None,
        help="Directory to save the trained model",
    )

    parser.add_argument("--exp-dir", type=Path, help="Experiment directory (default: config)")
    parser.add_argument(
        "--training-data-dir", "--training-datadir", type=Path,
        help="Directory containing ML-ready CSVs (default: config or platform ml_ready)",
    )
    parser.add_argument("--resolution", type=float, help="Dataset resolution (default: config)")
    parser.add_argument("--run-name", type=str, help="MLflow run name", default="climate_zones_train_lightning")

    args = parser.parse_args(argv)
    with args.config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    exp_dir = args.exp_dir or Path(config.get("exp_dir", "experiments/climate_zones"))
    training_data_dir = args.training_data_dir
    if training_data_dir is None:
        training_data_dir = (
            Path(config["training_data_dir"]) if config.get("training_data_dir")
            else get_platform_dir(config["platform"], config) / "ml_ready"
        )
    learning_rate = args.learning_rate if args.learning_rate is not None else config.get("learning_rate", 0.001)
    batch_size = args.batch_size if args.batch_size is not None else config.get("batch_size", 16)
    num_epochs = args.num_epochs if args.num_epochs is not None else config.get("num_epochs", 10)
    if not 0 < learning_rate < float("inf") or batch_size < 1 or num_epochs < 1:
        parser.error("learning rate must be finite and positive; batch size and epochs must be positive")
    start_epoch_num = (
        args.start_epoch_num if args.start_epoch_num is not None
        else config.get("start_epoch_num", 0)
    )
    checkpoint_path = args.starting_checkpoint or config.get("starting_checkpoint")
    starting_checkpoint = Path(checkpoint_path) if checkpoint_path else None
    if start_epoch_num < 0:
        parser.error("--start-epoch-num must be non-negative")
    if start_epoch_num > 0:
        if starting_checkpoint is None:
            parser.error("--starting-checkpoint is required when --start-epoch-num is positive")
        if not starting_checkpoint.is_file():
            parser.error(f"Checkpoint not found: {starting_checkpoint}")

    return TrainConfig(
        config_path=args.config_path,
        learning_rate=learning_rate,
        batch_size=batch_size,
        num_epochs=num_epochs,
        model_output_dir=args.model_output_dir or Path(
            config.get("model_output_dir") or exp_dir / "models"
        ),
        exp_dir=exp_dir,
        training_data_dir=training_data_dir,
        resolution=args.resolution if args.resolution is not None else config.get("resolution", 1.0),
        start_epoch_num=start_epoch_num,
        starting_checkpoint=starting_checkpoint,
        run_name=args.run_name,
    )


def get_platform_dir(select_platform: str, config: Dict) -> Path:
    """Resolve root data directory from config platform mapping."""
    try:
        root_path = Path(config["default_dirs"][select_platform]) / "climate_zones"
    except KeyError:
        root_path = Path(os.environ["HOME"]) / "climate_zones"
    return root_path


def get_classification_metrics(
    model: torch.nn.Module,
    dataset: ClimateZonesDataset,
    set_label: str,
    class_labels: List[str],
) -> pd.DataFrame:
    """Calculate per-class precision and recall for a dataset split."""
    model.eval()
    with torch.no_grad():
        logits = model(dataset.x).cpu().numpy()
    y_pred = np.argmax(logits, axis=1)
    y_true = dataset.y.numpy()

    precision = sklearn.metrics.precision_score(
        y_true,
        y_pred,
        average=None,
        labels=list(range(len(class_labels))),
        zero_division=0,
    )
    recall = sklearn.metrics.recall_score(
        y_true,
        y_pred,
        average=None,
        labels=list(range(len(class_labels))),
        zero_division=0,
    )

    return pd.DataFrame(
        {
            "climate_group": class_labels,
            f"precision_{set_label}": precision,
            f"recall_{set_label}": recall,
        }
    )


def prepare_data(
    config: Dict,
    training_data_dir: Optional[Path] = None,
    resolution: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], str]:
    """Load ML-ready CSVs and return train/val/test splits and feature metadata.

    ``training_data_dir`` and ``resolution`` override their config entries.
    Otherwise the data directory falls back to the platform's ``ml_ready``
    subdirectory. Target and split fractions are also taken from the config.
    """
    if training_data_dir is not None:
        ml_ready_dir = training_data_dir
    elif config.get("training_data_dir"):
        ml_ready_dir = Path(config["training_data_dir"])
    else:
        ml_ready_dir = get_platform_dir(config["platform"], config) / "ml_ready"

    resolutions_dict = {float(k): v for k, v in config["resolutions_names"].items()}
    current_res = resolution if resolution is not None else config.get("resolution", 1.0)
    ml_ready_fname_template = config["csv_out_template"]
    mlready_data_path = ml_ready_dir / ml_ready_fname_template.format(
        resolution=resolutions_dict[current_res]
    )

    if not mlready_data_path.is_file():
        raise FileNotFoundError(f"ML-ready CSV not found: {mlready_data_path}")

    zones_df = pd.read_csv(mlready_data_path)

    predictors_dict = {
        "precip_mean": [
            c for c in zones_df.columns if "precipitation" in c and "mean" in c
        ],
        "temp_mean": [
            c for c in zones_df.columns if "air_temperature" in c and "mean" in c
        ],
    }
    predictors = predictors_dict["precip_mean"] + predictors_dict["temp_mean"]
    target_var = config.get("target_var", "climate_group")

    random_seed = config["random_seed"]
    test_frac = config.get("test_fraction", 0.1)
    val_frac = config.get("val_fraction", 0.1)
    val_frac_sub = val_frac / (1.0 - test_frac)

    test_df = zones_df.groupby(["period_start", "scenario"]).sample(
        frac=test_frac,
        random_state=random_seed,
    )
    remain_df = zones_df.drop(test_df.index)
    val_df = remain_df.groupby(["period_start", "scenario"]).sample(
        frac=val_frac_sub,
        random_state=random_seed,
    )
    train_df = remain_df.drop(val_df.index)

    return train_df, val_df, test_df, predictors, target_var

def get_data_loaders(cfg: TrainConfig, tutorial_config: Dict, batch_size: int) -> Tuple[ClimateZonesDataset, ClimateZonesDataset, ClimateZonesDataset, torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, List[str], str]:
    """Prepare data loaders for training, validation, and testing."""
    train_df, val_df, test_df, predictors, target_var = prepare_data(
        tutorial_config, cfg.training_data_dir, cfg.resolution
    )

    scaler = sklearn.preprocessing.StandardScaler()
    scaler.fit(train_df[predictors])

    label_encoder = sklearn.preprocessing.LabelEncoder()
    label_encoder.fit(train_df[target_var])

    cz_train_ds = ClimateZonesDataset(
        train_df, predictors, target_var, scaler, label_encoder
    )
    cz_val_ds = ClimateZonesDataset(val_df, predictors, target_var, scaler, label_encoder)
    cz_test_ds = ClimateZonesDataset(test_df, predictors, target_var, scaler, label_encoder)

    cz_train_loader = torch.utils.data.DataLoader(
        cz_train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=1,
    )
    cz_val_loader = torch.utils.data.DataLoader(
        cz_val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=1,
    )
    cz_test_loader = torch.utils.data.DataLoader(
        cz_test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=1,
    )


    scaler_stats = {
        "input_mean": [float(v) for v in scaler.mean_],
        "input_scale": [float(v) for v in scaler.scale_],
        "target_classes": [str(c) for c in label_encoder.classes_],
    }

    return cz_train_ds, cz_val_ds, cz_test_ds, cz_train_loader, cz_val_loader, cz_test_loader, predictors, target_var, scaler_stats

class StartingEpochCheck(lightning.Callback):
    """Reject a checkpoint whose next epoch differs from the requested start.

    Lightning restores loop counters as well as weights and optimizer state.
    Check the first epoch before any training batches, rather than relabelling
    checkpoint progress and risking skipped or repeated epochs.
    """

    def __init__(self, expected_epoch: int) -> None:
        """Store the zero-based epoch expected for the first training batch."""
        self.expected_epoch = expected_epoch
        self._checked = False

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        """Validate the restored counter once, before the first training batch."""
        if not self._checked:
            if trainer.current_epoch != self.expected_epoch:
                raise ValueError(
                    f"Checkpoint resumes at epoch {trainer.current_epoch}, but "
                    f"--start-epoch-num is {self.expected_epoch}. Use an epoch-end "
                    "checkpoint from the immediately preceding epoch."
                )
            self._checked = True


def fit_model(
    cfg: TrainConfig,
    model: ClimateZoneClassifier,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
) -> None:
    """Fit fresh weights or restore full Lightning state for additional epochs.

    A zero start epoch always ignores ``starting_checkpoint``. Otherwise
    Lightning restores model, optimizer and loop state from that checkpoint.
    """
    checkpoint = str(cfg.starting_checkpoint) if cfg.start_epoch_num > 0 else None
    if checkpoint is not None:
        # Check before fit: Lightning can skip the loop if the checkpoint is
        # already beyond max_epochs, in which case epoch callbacks never run.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        next_epoch = state["epoch"] + 1
        del state
        if next_epoch != cfg.start_epoch_num:
            raise ValueError(
                f"Checkpoint's next epoch is {next_epoch}, but "
                f"--start-epoch-num is {cfg.start_epoch_num}."
            )
    checkpoint_callback = lightning.pytorch.callbacks.ModelCheckpoint(
        dirpath=cfg.model_output_dir,
        save_top_k=3,
        monitor="val_loss",
    )
    # MIG slices are exposed as a single device per task, so several DDP ranks
    # may end up on the same partition; NCCL refuses that unless enabled.
    os.environ.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
    trainer = lightning.Trainer(
        max_epochs=cfg.start_epoch_num + cfg.num_epochs,
        callbacks=[checkpoint_callback, StartingEpochCheck(cfg.start_epoch_num)],
    )
    print(
        f"Resuming {checkpoint} at epoch {cfg.start_epoch_num}"
        if checkpoint else "Starting training from random weights at epoch 0"
    )
    trainer.fit(
        model=model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=checkpoint,
    )


def train_model(cfg: TrainConfig, tutorial_config: Dict, cz_train_loader, cz_val_loader, cz_test_loader, cz_train_ds, cz_val_ds, cz_test_ds, predictors, target_var, scaler_stats) -> ClimateZoneClassifier:
    """Execute end-to-end training and logging with MLflow."""


    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    mlflow_port = os.environ.get("MLFLOW_PORT", "4455")
    mlflow_server_uri = f"http://localhost:{mlflow_port}"
    mlflow.set_tracking_uri(mlflow_server_uri)
    mlflow.pytorch.autolog()

    exp_name = "climate_zones_torch_nn"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name)
    exp = mlflow.get_experiment_by_name(exp_name)

    training_params = {
        "batch_size": cfg.batch_size,
        "num_epochs": cfg.num_epochs,
        "start_epoch_num": cfg.start_epoch_num,
        "starting_checkpoint": str(cfg.starting_checkpoint) if cfg.start_epoch_num > 0 else None,
        "learning_rate": cfg.learning_rate,
        "loss": "CrossEntropyLoss",
        "optimizer": "Adam",
    }


    cz_classifier = ClimateZoneClassifier(
        input_dim=len(predictors),
        num_classes=len(scaler_stats["target_classes"]),
        loss_function=torch.nn.CrossEntropyLoss(),
        learning_rate=cfg.learning_rate,
    )

    run_kwargs = {"experiment_id": exp.experiment_id}
    if cfg.run_name is not None:
        run_kwargs["run_name"] = cfg.run_name

    with mlflow.start_run(**run_kwargs) as current_run:
        print(f"MLflow run id: {current_run.info.run_id}")
        mlflow.log_params(training_params)
        mlflow.log_dict(scaler_stats, "stats.json")

        fit_model(cfg, cz_classifier, cz_train_loader, cz_val_loader)

        class_labels = scaler_stats["target_classes"]
        train_metrics = get_classification_metrics(
            cz_classifier, cz_train_ds, "train", class_labels,
        )
        val_metrics = get_classification_metrics(
            cz_classifier, cz_val_ds, "val", class_labels,
        )
        test_metrics = get_classification_metrics(
            cz_classifier, cz_test_ds, "test", class_labels,
        )

        metrics_df = train_metrics.merge(val_metrics, on="climate_group").merge(
            test_metrics, on="climate_group"
        )
        mlflow.log_table(metrics_df, "metrics.json")
    return cz_classifier

def main(argv: Optional[List[str]] = None) -> None:
    """Parse args and run training."""
    cfg = parse_args(argv)
    cfg.exp_dir.mkdir(parents=True, exist_ok=True)
    cfg.model_output_dir.mkdir(parents=True, exist_ok=True)
    with cfg.config_path.open("r", encoding="utf-8") as fp:
        tutorial_config = json.load(fp)
    (cz_train_ds,
     cz_val_ds,
     cz_test_ds,
     cz_train_loader,
     cz_val_loader,
     cz_test_loader,
     predictors,
     target_var,
     scaler_stats) = get_data_loaders(cfg, tutorial_config, cfg.batch_size)
    cz_classifier = train_model(
        cfg, tutorial_config, cz_train_loader, cz_val_loader, cz_test_loader,
        cz_train_ds, cz_val_ds, cz_test_ds, predictors, target_var, scaler_stats,
    )
    print(cz_classifier)

if __name__ == "__main__":
    main()
