"""Tests for Lightning training CLI defaults, data selection and launcher wiring."""

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import torch

import climatezones_training_lightning as training


@pytest.fixture
def config_path(tmp_path):
    """Write configuration with distinctive values to exercise config fallbacks."""
    config = {
        "platform": "test",
        "default_dirs": {"test": str(tmp_path)},
        "exp_dir": str(tmp_path / "experiment"),
        "training_data_dir": str(tmp_path / "data"),
        "model_output_dir": str(tmp_path / "models"),
        "resolution": 0.5,
        "learning_rate": 0.02,
        "batch_size": 8,
        "num_epochs": 3,
        "resolutions_names": {"0.5": "0p5", "1.0": "1p0"},
        "csv_out_template": "climate_zones_{resolution}.csv",
        "target_var": "climate_subgroup",
        "random_seed": 12345,
        "test_fraction": 0.2,
        "val_fraction": 0.2,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_config_defaults(config_path, tmp_path):
    cfg = training.parse_args(["--config-path", str(config_path)])
    assert cfg.exp_dir == tmp_path / "experiment"
    assert cfg.training_data_dir == tmp_path / "data"
    assert cfg.model_output_dir == tmp_path / "models"
    assert (cfg.learning_rate, cfg.batch_size, cfg.num_epochs, cfg.resolution) == (0.02, 8, 3, 0.5)
    assert cfg.start_epoch_num == 0
    assert cfg.starting_checkpoint is None


@pytest.mark.parametrize("from_config", [False, True])
def test_resume_arguments(config_path, tmp_path, from_config):
    checkpoint = tmp_path / "epoch=2.ckpt"
    checkpoint.touch()
    args = ["--config-path", str(config_path)]
    if from_config:
        config = json.loads(config_path.read_text())
        config.update(start_epoch_num=3, starting_checkpoint=str(checkpoint))
        config_path.write_text(json.dumps(config))
    else:
        args += ["--start-epoch-num", "3", "--starting-checkpoint", str(checkpoint)]
    cfg = training.parse_args(args)
    assert cfg.start_epoch_num == 3
    assert cfg.starting_checkpoint == checkpoint


@pytest.mark.parametrize("args", [
    ["--start-epoch-num", "-1"],
    ["--start-epoch-num", "2"],
    ["--start-epoch-num", "2", "--starting-checkpoint", "/missing/checkpoint.ckpt"],
])
def test_invalid_resume_arguments(config_path, args):
    with pytest.raises(SystemExit):
        training.parse_args(["--config-path", str(config_path), *args])


def test_zero_epoch_overrides_config_and_ignores_checkpoint(config_path):
    config = json.loads(config_path.read_text())
    config.update(start_epoch_num=5, starting_checkpoint="/missing/checkpoint.ckpt")
    config_path.write_text(json.dumps(config))
    cfg = training.parse_args(["--config-path", str(config_path), "--start-epoch-num", "0"])
    assert cfg.start_epoch_num == 0


def test_fresh_fit_does_not_load_checkpoint(config_path, monkeypatch):
    cfg = training.parse_args([
        "--config-path", str(config_path),
        "--starting-checkpoint", "/missing/checkpoint.ckpt",
    ])
    trainer_class = Mock()
    monkeypatch.setattr(training.lightning, "Trainer", trainer_class)
    model, train_loader, val_loader = Mock(), Mock(), Mock()
    training.fit_model(cfg, model, train_loader, val_loader)
    assert trainer_class.call_args.kwargs["max_epochs"] == cfg.num_epochs
    trainer_class.return_value.fit.assert_called_once_with(
        model=model, train_dataloaders=train_loader, val_dataloaders=val_loader,
        ckpt_path=None,
    )


def test_resume_restores_weights_optimizer_and_epoch(config_path, tmp_path, monkeypatch):
    """Run real CPU training before and after an epoch-end Lightning checkpoint."""
    trainer_class = training.lightning.Trainer
    records = []

    class Recorder(training.lightning.Callback):
        """Capture the state before any batches in the resumed invocation."""

        def on_train_epoch_start(self, trainer, model):
            records.append((
                trainer.current_epoch, trainer.global_step,
                {key: value.detach().clone() for key, value in model.state_dict().items()},
                deepcopy(trainer.optimizers[0].state_dict()),
            ))

    trainers = []

    def cpu_trainer(**kwargs):
        """Keep the real training loop small, deterministic and independent of MLflow."""
        kwargs["callbacks"].append(Recorder())
        trainer = trainer_class(
            **kwargs, accelerator="cpu", devices=1, logger=False,
            enable_progress_bar=False, enable_model_summary=False,
            num_sanity_val_steps=0,
        )
        trainers.append(trainer)
        return trainer

    monkeypatch.setattr(training.lightning, "Trainer", cpu_trainer)
    cfg = training.parse_args(["--config-path", str(config_path), "--num-epochs", "2"])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(8, 2), torch.arange(8) % 2),
        batch_size=4,
    )

    def new_model():
        """Construct independent random weights to distinguish them from restored weights."""
        return training.ClimateZoneClassifier(2, 2, torch.nn.CrossEntropyLoss(), 0.01)

    first_model = new_model()
    training.fit_model(cfg, first_model, loader, loader)
    checkpoint = tmp_path / "resume.ckpt"
    trainers[0].save_checkpoint(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)

    records.clear()
    cfg.start_epoch_num = 2
    cfg.starting_checkpoint = checkpoint
    training.fit_model(cfg, new_model(), loader, loader)
    assert [record[0] for record in records] == [2, 3]
    assert records[0][1] == saved["global_step"]
    for key, tensor in saved["state_dict"].items():
        torch.testing.assert_close(records[0][2][key], tensor)
    optimizer_state = records[0][3]["state"]
    for key, state in saved["optimizer_states"][0]["state"].items():
        for field in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(optimizer_state[key][field], state[field])
    assert trainers[1].global_step == saved["global_step"] + 4

    cfg.start_epoch_num = 1
    with pytest.raises(ValueError, match="Checkpoint's next epoch is 2"):
        training.fit_model(cfg, new_model(), loader, loader)


def test_cli_overrides_config(config_path, tmp_path):
    cfg = training.parse_args([
        "--config-path", str(config_path),
        "--exp-dir", str(tmp_path / "new experiment"),
        "--training-datadir", str(tmp_path / "new data"),
        "--model-output-dir", str(tmp_path / "new models"),
        "--learning-rate", "0.01", "--batch-size", "4", "--num-epochs", "5",
        "--resolution", "1.0",
    ])
    assert cfg.exp_dir == tmp_path / "new experiment"
    assert cfg.training_data_dir == tmp_path / "new data"
    assert cfg.model_output_dir == tmp_path / "new models"
    assert (cfg.learning_rate, cfg.batch_size, cfg.num_epochs, cfg.resolution) == (0.01, 4, 5, 1.0)


def test_platform_fallback(config_path, tmp_path):
    config = json.loads(config_path.read_text())
    config["training_data_dir"] = None
    config["model_output_dir"] = None
    config_path.write_text(json.dumps(config))
    cfg = training.parse_args(["--config-path", str(config_path)])
    assert cfg.training_data_dir == tmp_path / "climate_zones" / "ml_ready"
    assert cfg.model_output_dir == tmp_path / "experiment" / "models"


@pytest.mark.parametrize("args", [
    ["--learning-rate", "0"], ["--batch-size", "0"], ["--num-epochs", "-1"],
])
def test_invalid_training_options(config_path, args):
    with pytest.raises(SystemExit):
        training.parse_args(["--config-path", str(config_path), *args])


def test_prepare_data_uses_directory_resolution_and_config_splits(config_path, tmp_path):
    config = json.loads(config_path.read_text())
    data_dir = tmp_path / "override data"
    data_dir.mkdir()
    frame = pd.DataFrame({
        "period_start": [1901] * 100,
        "scenario": ["historic"] * 100,
        "precipitation_1.0_mean": range(100),
        "air_temperature_1.0_mean": range(100),
        "climate_subgroup": ["Af", "ET"] * 50,
    })
    frame.to_csv(data_dir / "climate_zones_1p0.csv", index=False)
    train, val, test, predictors, target = training.prepare_data(config, data_dir, 1.0)
    assert (len(train), len(val), len(test)) == (60, 20, 20)
    assert predictors == ["precipitation_1.0_mean", "air_temperature_1.0_mean"]
    assert target == "climate_subgroup"


def test_main_passes_resolved_config_and_datasets(config_path, tmp_path, monkeypatch):
    datasets_and_loaders = tuple(object() for _ in range(6))
    get_loaders = Mock(return_value=(*datasets_and_loaders, ["feature"], "climate_group", {}))
    train_model = Mock()
    monkeypatch.setattr(training, "get_data_loaders", get_loaders)
    monkeypatch.setattr(training, "train_model", train_model)
    training.main(["--config-path", str(config_path)])
    cfg = get_loaders.call_args.args[0]
    assert cfg.training_data_dir == tmp_path / "data"
    assert cfg.model_output_dir.is_dir()
    assert train_model.call_args.args[2:8] == (
        *datasets_and_loaders[3:], *datasets_and_loaders[:3],
    )


@pytest.mark.parametrize("env_only", [False, True])
def test_launcher_exports_and_forwards_arguments(tmp_path, env_only):
    script = Path(training.__file__).with_name("run_climate_zones_train_lightning.sh")
    command = '''
conda() { printf 'conda:%s\\n' "$*"; }
mlflow() { exec sleep 60; }
curl() { return 0; }
python() {
    printf 'env:%s\\n' "$REPO_ROOT" "$EXP_DIR" "$TRAINING_DATADIR" "$MODEL_OUTPUT_DIR" "$CONDA_ENV"
    printf 'arg:%s\\n' "$@"
}
export -f conda mlflow curl python
bash "$@"
'''
    values = [str(tmp_path / name) for name in ("repo root", "experiment", "data", "models")]
    env = os.environ.copy()
    if env_only:
        env.update(zip(
            ("REPO_ROOT", "EXP_DIR", "TRAINING_DATADIR", "MODEL_OUTPUT_DIR", "CONDA_ENV"),
            [*values, "test_env"],
        ))
    args = [] if env_only else [*values, "test_env", "--num-epochs", "7"]
    result = subprocess.run(
        ["bash", "-c", command, "launcher-test", str(script), *args],
        check=True, capture_output=True, text=True, timeout=15, env=env,
    )
    for value in [*values, "test_env"]:
        assert f"env:{value}\n" in result.stdout
    assert "conda:activate test_env" in result.stdout
    if not env_only:
        assert "arg:--num-epochs\narg:7\n" in result.stdout
    assert "arg:--training-data-dir" in result.stdout
    assert "arg:--model-output-dir" in result.stdout
