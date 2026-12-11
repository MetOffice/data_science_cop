#!/usr/bin/env python
"""Train a climate-zone classifier with PyTorch and track runs in MLflow.

This script refactors the original notebook export into a standard Python CLI.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import datetime

import mlflow
import numpy as np
import pandas as pd
import sklearn.metrics
import sklearn.preprocessing
import torch

MODEL_CHECKPOINT_FNAME = "cz_checkpoint_{epoch}.pth"
OPTIMISIER_CHECKPOINT_FNAME = "cz_optimiser_{epoch}.pth"
MODEL_FINAL_FNAME = "cz_model.pth"
STATS_FNAME = "stats.json"

@dataclass
class TrainConfig:
    """Runtime training configuration parsed from command-line arguments."""

    config_path: Path
    learning_rate: float
    batch_size: int
    num_epochs: int
    starting_checkpoint: Path
    optimizer_checkpoint: Path | None
    start_epoch_num: int
    output_dir: Path
    input_dir: Path
    resolution: str
    run_name: str | None
    num_workers: int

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

        self.x = x_scaled
        self.y = y_encoded

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.x[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
        )


class ClimateZoneClassifier(torch.nn.Module):
    """Simple feed-forward neural network for climate-zone classification."""

    def __init__(self, input_dim: int, num_classes: int) -> None:
        super().__init__()
        self.layer1 = torch.nn.Linear(input_dim, 60)
        self.act1 = torch.nn.ReLU()
        self.layer2 = torch.nn.Linear(60, 60)
        self.act2 = torch.nn.ReLU()
        self.layer3 = torch.nn.Linear(60, 60)
        self.act3 = torch.nn.ReLU()
        self.output = torch.nn.Linear(60, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.layer1(x))
        x = self.act2(self.layer2(x))
        x = self.act3(self.layer3(x))
        return self.output(x)


def parse_args() -> TrainConfig:
    """Parse command-line arguments for model training."""
    parser = argparse.ArgumentParser(description="Train climate-zone PyTorch model")
    parser.add_argument(
        "--config-path",
        type=Path,
        required=True,
        help="Path to the JSON config file",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        required=True,
        help="Optimizer learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        required=True,
        help="Training batch size",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        required=True,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--starting-checkpoint",
        type=Path,
        help="Path to checkpoint to start training from. If not provided, then it is a cold start to train from randomised weights",
        default=None,
    )
    parser.add_argument(
        "--optimizer-checkpoint",
        type=Path,
        help=(
            "Path to a training-state checkpoint (as saved by this script, containing the "
            "optimizer state, model state and epoch) used to restore the optimizer when "
            "resuming training. Only used if a starting checkpoint is provided. If not "
            "provided, a new optimizer is initialised."
        ),
        default=None,
    )
    parser.add_argument(
        '--run-name',
        type=str,
        default=None,
        help='The name of the MLflow run',
    )

    parser.add_argument(
        '--start-epoch-num',
        type=int,
        default=0,
        help='The number of the first epoch in this training job. This is only used if a starting checkpoint is provided',
    )

    parser.add_argument(
        '--output-dir',
        type=Path,
        help='Directory to output the trained model',
        default=Path.cwd(),
    )

    parser.add_argument(
        '--input-dir',
        type=Path,
        help='Directory to input the training data',
        default=None,
    )

    parser.add_argument(
        '--resolution',
        type=str,
        help='Resolution of the training data',
        default="1.0",
    )

    parser.add_argument(
        '--num-workers',
        type=int,
        help='Number of workers for data loading',
        default=0,
    )

    args = parser.parse_args()

    if args.starting_checkpoint is None:
        start_epoch_num = 0
        optimizer_checkpoint = None
        if args.optimizer_checkpoint is not None:
            print("Warning: --optimizer-checkpoint ignored as no --starting-checkpoint was provided")
    else:
        start_epoch_num = args.start_epoch_num
        optimizer_checkpoint = args.optimizer_checkpoint

    return TrainConfig(
        config_path=args.config_path,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        starting_checkpoint=args.starting_checkpoint,
        optimizer_checkpoint=optimizer_checkpoint,
        start_epoch_num=start_epoch_num,
        output_dir=args.output_dir,
        input_dir=args.input_dir,
        run_name=args.run_name,
        resolution=args.resolution,
        num_workers=args.num_workers,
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
    dataset: torch.utils.data.DataLoader,
    set_label: str,
    class_labels: List[str],
    device: torch.device,
) -> pd.DataFrame:
    """Calculate per-class precision and recall for a dataset split."""
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for batch_x, batch_y in dataset:
            logits = model(batch_x.to(device))
            predictions.append(torch.argmax(logits, dim=1).cpu().numpy())
            targets.append(batch_y.cpu().numpy())
    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)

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


def prepare_data(cmd_config: TrainConfig, tutorial_config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], str]:
    """Load prepared CSV data and return train/val/test splits plus feature metadata."""
    current_platform = tutorial_config["platform"]
    if cmd_config.input_dir is None:
        root_data_dir = get_platform_dir(current_platform, tutorial_config)
        ml_ready_dir = root_data_dir / "ml_ready"
    else:
        root_data_dir = cmd_config.input_dir
        ml_ready_dir = root_data_dir


    resolutions_dict = {float(k): v for k, v in tutorial_config["resolutions_names"].items()}
    current_res = float(cmd_config.resolution)
    ml_ready_fname_template = tutorial_config["csv_out_template"]
    mlready_data_path = ml_ready_dir / ml_ready_fname_template.format(
        resolution=resolutions_dict[current_res]
    )

    if mlready_data_path.is_file():
        print(f"Loading ML-ready CSV: {mlready_data_path}")
    else:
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
    target_var = tutorial_config["target_variable"]

    random_seed = tutorial_config["random_seed"]
    test_frac = tutorial_config["test_fraction"]
    val_frac = tutorial_config["val_fraction"]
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


def train_model(cfg: TrainConfig) -> None:
    """Execute end-to-end training and logging with MLflow."""
    with cfg.config_path.open("r", encoding="utf-8") as fp:
        tutorial_config = json.load(fp)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df, val_df, test_df, predictors, target_var = prepare_data(cfg, tutorial_config)

    scaler = sklearn.preprocessing.StandardScaler()
    scaler.fit(train_df[predictors])

    label_encoder = sklearn.preprocessing.LabelEncoder()
    label_encoder.fit(train_df[target_var])

    cz_train_ds = ClimateZonesDataset(
        train_df, predictors, target_var, scaler, label_encoder
    )
    cz_val_ds = ClimateZonesDataset(val_df, predictors, target_var, scaler, label_encoder)
    cz_test_ds = ClimateZonesDataset(test_df, predictors, target_var, scaler, label_encoder)

    train_loader = torch.utils.data.DataLoader(
        cz_train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    val_loader = torch.utils.data.DataLoader(
        cz_val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    test_loader = torch.utils.data.DataLoader(
        cz_test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    start_epoch = cfg.start_epoch_num
    max_epoch = start_epoch + cfg.num_epochs

    # check if we are starting ffom random weights or loading a checkpoint to continue training (for exmaple in a cylc workflow)
    if cfg.starting_checkpoint is None:
        print("Starting training from scratch...")
        model = ClimateZoneClassifier(
            input_dim=len(predictors),
            num_classes=len(label_encoder.classes_),
        ).to(device)
    else:
        print(f'Loading model from checkpoint {cfg.starting_checkpoint} to run training from epoch {cfg.start_epoch_num}')
        model = torch.load(cfg.starting_checkpoint, weights_only=False, map_location=device).to(device)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    if cfg.optimizer_checkpoint is None:
        print("Initialising new Adam optimizer")
    else:
        print(f"Restoring optimizer state from {cfg.optimizer_checkpoint}")
        training_state = torch.load(cfg.optimizer_checkpoint, map_location=device)
        optimizer.load_state_dict(training_state["optimizer_state_dict"])
        # Honour the learning rate requested for this job rather than the saved one.
        for param_group in optimizer.param_groups:
            param_group["lr"] = cfg.learning_rate
        saved_epoch = training_state.get("epoch")
        if saved_epoch is not None and saved_epoch + 1 != start_epoch:
            print(
                f"Warning: optimizer checkpoint was saved after epoch {saved_epoch}, "
                f"but training is resuming at epoch {start_epoch}"
            )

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
        "learning_rate": cfg.learning_rate,
        "loss": "CrossEntropyLoss",
        "optimizer": "Adam",
    }

    scaler_stats = {
        "input_mean": [float(v) for v in scaler.mean_],
        "input_scale": [float(v) for v in scaler.scale_],
        "target_classes": [str(c) for c in label_encoder.classes_],
    }
    run_kwargs = {"experiment_id": exp.experiment_id}
    if cfg.run_name is not None:
        run_kwargs["run_name"] = cfg.run_name
    # make sure the output dir exists.
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(**run_kwargs) as current_run:
        print(f"MLflow run id: {current_run.info.run_id}")
        mlflow.log_params(training_params)
        if start_epoch == 0:
            mlflow.log_dict(scaler_stats, STATS_FNAME)
            with open(cfg.output_dir / STATS_FNAME, "w", encoding="utf-8") as fp:
                json.dump(scaler_stats, fp, indent=4)


        for epoch in range(start_epoch, max_epoch):
            model.train()
            epoch_loss_train = 0.0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                predictions = model(batch_x.to(device))
                loss = loss_fn(predictions, batch_y.to(device))
                loss.backward()
                optimizer.step()
                epoch_loss_train += float(loss.detach().cpu().item())
            epoch_loss_train /= len(train_loader)

            model.eval()
            epoch_loss_val = 0.0
            with torch.no_grad():
                for x_val, y_val in val_loader:
                    epoch_loss_val += float(
                        loss_fn(model(x_val.to(device)), y_val.to(device)).item()
                    )
            epoch_loss_val /= len(val_loader)

            mlflow.log_metrics(
                {
                    "cross_entropy_train": epoch_loss_train,
                    "cross_entropy_val": epoch_loss_val,
                },
                step=epoch,
            )
            print(
                f"Epoch {epoch + 1}/{max_epoch} - "
                f"train_loss={epoch_loss_train:.4f}, val_loss={epoch_loss_val:.4f}"
            )
            model_path = cfg.output_dir / MODEL_CHECKPOINT_FNAME.format(epoch=epoch)
            torch.save(model, model_path)
            mlflow.log_artifact(str(model_path))
            optimizer_path = cfg.output_dir / OPTIMISIER_CHECKPOINT_FNAME.format(epoch=epoch)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                optimizer_path,
            )
            mlflow.log_artifact(str(optimizer_path))

        class_labels = [str(c) for c in label_encoder.classes_]
        train_metrics = get_classification_metrics(
            model, train_loader, "train", class_labels, device
        )
        val_metrics = get_classification_metrics(
            model, val_loader, "val", class_labels, device
        )
        test_metrics = get_classification_metrics(
            model, test_loader, "test", class_labels, device
        )

        metrics_df = train_metrics.merge(val_metrics, on=target_var).merge(
            test_metrics, on=target_var
        )
        mlflow.log_table(metrics_df, "metrics.json")

        model_path = cfg.output_dir / MODEL_FINAL_FNAME
        torch.save(model, model_path)
        mlflow.log_artifact(str(model_path))


def main() -> None:
    """Parse args and run training."""
    cfg = parse_args()
    start_dt = datetime.datetime.now()
    train_model(cfg)
    end_dt = datetime.datetime.now()
    print(f"Training took {end_dt - start_dt}")

if __name__ == "__main__":
    main()
