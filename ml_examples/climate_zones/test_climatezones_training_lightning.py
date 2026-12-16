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
    """Write configuration used by data loading and CLI tests."""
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


def cli_args(config_path, *extra):
    return [
        "--config-path", str(config_path),
        "--learning-rate", "0.01",
        "--batch-size", "4",
        "--num-epochs", "5",
        *extra,
    ]


def test_cli_defaults_match_torch_training(config_path):
    cfg = training.parse_args(cli_args(config_path))
    assert cfg.input_dir is None
    assert cfg.output_dir == Path.cwd()
    assert (cfg.learning_rate, cfg.batch_size, cfg.num_epochs, cfg.resolution) == (
        0.01, 4, 5, "1.0",
    )
    assert cfg.start_epoch_num == 0
    assert cfg.starting_checkpoint is None


def test_resume_arguments(config_path, tmp_path):
    checkpoint = tmp_path / "cz_checkpoint_2.ckpt"
    checkpoint.touch()
    args = cli_args(
        config_path, "--start-epoch-num", "3", "--starting-checkpoint", str(checkpoint),
    )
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
        training.parse_args(cli_args(config_path, *args))


def test_zero_epoch_ignores_checkpoint(config_path):
    cfg = training.parse_args(cli_args(
        config_path, "--starting-checkpoint", "/missing/checkpoint.ckpt",
    ))
    assert cfg.start_epoch_num == 0


def test_fresh_fit_does_not_load_checkpoint(config_path, monkeypatch):
    cfg = training.parse_args(cli_args(
        config_path,
        "--starting-checkpoint", "/missing/checkpoint.ckpt",
    ))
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
    cfg = training.parse_args(cli_args(config_path, "--num-epochs", "2"))
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.randn(8, 2), torch.arange(8) % 2),
        batch_size=4,
    )

    def new_model():
        """Construct independent random weights to distinguish them from restored weights."""
        return training.ClimateZoneClassifier(2, 2, 0.01)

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
    cfg = training.parse_args(cli_args(
        config_path,
        "--input-dir", str(tmp_path / "new data"),
        "--output-dir", str(tmp_path / "new models"),
        "--resolution", "1.0",
    ))
    assert cfg.input_dir == tmp_path / "new data"
    assert cfg.output_dir == tmp_path / "new models"
    assert (cfg.learning_rate, cfg.batch_size, cfg.num_epochs, cfg.resolution) == (
        0.01, 4, 5, "1.0",
    )


def test_platform_fallback(config_path, tmp_path):
    assert training.get_platform_dir("test", json.loads(config_path.read_text())) == tmp_path / "climate_zones"


@pytest.mark.parametrize("args", [
    ["--learning-rate", "0"], ["--batch-size", "0"], ["--num-epochs", "-1"],
])
def test_invalid_training_options(config_path, args):
    with pytest.raises(SystemExit):
        training.parse_args(cli_args(config_path, *args))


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
    train, val, test, predictors, target = training.prepare_data(config, data_dir, "1.0")
    assert (len(train), len(val), len(test)) == (60, 20, 20)
    assert predictors == ["precipitation_1.0_mean", "air_temperature_1.0_mean"]
    assert target == "climate_subgroup"


def test_main_passes_resolved_config_and_datasets(config_path, tmp_path, monkeypatch):
    train_model = Mock()
    monkeypatch.setattr(training, "train_model", train_model)
    training.main(cli_args(config_path, "--output-dir", str(tmp_path / "models")))
    cfg = train_model.call_args.args[0]
    assert cfg.output_dir == tmp_path / "models"
    assert cfg.output_dir.is_dir()


def test_launcher_exports_and_forwards_arguments(tmp_path):
    script = Path(training.__file__).with_name("run_climate_zones_train_lightning.sh")
    command = '''
conda() { printf 'conda:%s\\n' "$*"; }
mlflow() { return 0; }
sleep() { :; }
python() {
    printf 'env:%s\\n' "$REPO_ROOT" "$LOG_DIR" "$TRAINING_DATA_DIR" "$MODEL_OUTPUT_DIR" "$CONDA_ENV_NAME"
    printf 'arg:%s\\n' "$@"
}
export -f conda mlflow sleep python
bash "$@"
'''
    repo_root = tmp_path / "repo root"
    (repo_root / "ml_examples" / "climate_zones").mkdir(parents=True)
    values = [str(repo_root), *(str(tmp_path / name) for name in ("logs", "data", "models"))]
    env = os.environ.copy()
    env.update(BATCH_SIZE="32", NUM_EPOCHS="15", START_EPOCH_NUM="0")
    args = [*values, "test_env"]
    result = subprocess.run(
        ["bash", "-c", command, "launcher-test", str(script), *args],
        check=True, capture_output=True, text=True, timeout=15, env=env,
    )
    for value in [*values, "test_env"]:
        assert f"env:{value}\n" in result.stdout
    assert "conda:activate test_env" in result.stdout
    assert "arg:--num-epochs\narg:15\n" in result.stdout
    assert "arg:--input-dir" in result.stdout
    assert "arg:--output-dir" in result.stdout
