# (C) British Crown Copyright 2017-2026, Met Office.
# Please see LICENSE.md for license details.
"""Tests for the key functions in ``climatezones_evaluation_torch.py``.

Run with::

    python -m pytest test_climatezones_evaluation.py
"""

import json
import os
import subprocess
from pathlib import Path

import numpy
import pandas
import pytest
import torch

import climatezones_evaluation_torch as cze
from climatezones_training_torch import ClimateZoneClassifier

CLASSES = ["A", "B", "C", "D", "E"]
MONTHS = range(1, 13)


@pytest.fixture
def zones_df() -> pandas.DataFrame:
    """Synthetic ML-ready dataframe resembling the climate zones CSV."""
    rng = numpy.random.default_rng(0)
    n_rows = 400
    data = {}
    for month in MONTHS:
        data[f"precipitation_{month}.0_mean"] = rng.random(n_rows) * 100
        data[f"precipitation_{month}.0_std"] = rng.random(n_rows)
        data[f"air_temperature_{month}.0_mean"] = rng.random(n_rows) * 40 - 10
        data[f"air_temperature_{month}.0_std"] = rng.random(n_rows)
    data["period_start"] = numpy.repeat([1961, 1991], n_rows // 2)
    data["scenario"] = numpy.tile(["historic", "ssp245"], n_rows // 2)
    data["climate_group"] = numpy.array(CLASSES)[numpy.arange(n_rows) % len(CLASSES)]
    return pandas.DataFrame(data)


@pytest.fixture
def tutorial_config(tmp_path: Path) -> dict:
    """Minimal tutorial config pointing at a temporary data directory."""
    return {
        "platform": "test",
        "default_dirs": {"test": str(tmp_path)},
        "random_seed": 12345,
        "resolutions_names": {"0.5": "0p5", "1.0": "1p0"},
        "csv_out_template": "climate_zones_{resolution}.csv",
        "test_fraction": 0.1,
        "val_fraction": 0.1,
        "target_var": "climate_group",
    }


def test_get_platform_dir_known_platform(tutorial_config):
    root = cze.get_platform_dir("test", tutorial_config)
    assert root == Path(tutorial_config["default_dirs"]["test"]) / "climate_zones"


def test_get_platform_dir_unknown_platform_falls_back_to_home(tutorial_config, monkeypatch):
    monkeypatch.setenv("HOME", "/fake/home")
    assert cze.get_platform_dir("unknown", tutorial_config) == Path("/fake/home/climate_zones")


def test_get_ml_ready_path(tutorial_config):
    path = cze.get_ml_ready_path(tutorial_config, 1.0, training_data_dir=None)
    expected = (
        Path(tutorial_config["default_dirs"]["test"])
        / "climate_zones"
        / "ml_ready"
        / "climate_zones_1p0.csv"
    )
    assert path == expected


def test_get_ml_ready_path_argument(tutorial_config):
    arg_data_path = Path('/path/to/training/data')
    path = cze.get_ml_ready_path(tutorial_config, 1.0, training_data_dir=arg_data_path)
    expected = (
        arg_data_path
        / "climate_zones_1p0.csv"
    )
    assert path == expected

def test_get_predictors_selects_precip_then_temp_means(zones_df):
    predictors = cze.get_predictors(list(zones_df.columns))
    assert len(predictors) == 24
    assert all("mean" in p for p in predictors)
    assert all("precipitation" in p for p in predictors[:12])
    assert all("air_temperature" in p for p in predictors[12:])


def test_split_data_is_disjoint_and_complete(zones_df):
    train_df, val_df, test_df = cze.split_data(zones_df, 0.1, 0.1, random_seed=1)
    indices = [set(df.index) for df in (train_df, val_df, test_df)]
    assert not indices[0] & indices[1]
    assert not indices[0] & indices[2]
    assert not indices[1] & indices[2]
    assert set().union(*indices) == set(zones_df.index)
    assert len(test_df) == pytest.approx(0.1 * len(zones_df), abs=4)
    assert len(val_df) == pytest.approx(0.1 * len(zones_df), abs=4)


def test_split_data_is_reproducible(zones_df):
    first = cze.split_data(zones_df, 0.1, 0.1, random_seed=42)
    second = cze.split_data(zones_df, 0.1, 0.1, random_seed=42)
    for df1, df2 in zip(first, second):
        assert df1.index.equals(df2.index)


def test_build_input_scaler_matches_fitted_scaler(zones_df):
    predictors = cze.get_predictors(list(zones_df.columns))
    x = zones_df[predictors].to_numpy()
    stats = {"input_mean": x.mean(axis=0).tolist(), "input_scale": x.std(axis=0).tolist()}
    scaled = cze.build_input_scaler(stats).transform(x)
    numpy.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-10)
    numpy.testing.assert_allclose(scaled.std(axis=0), 1.0)


def test_build_target_encoder_round_trip():
    encoder = cze.build_target_encoder({"target_classes": CLASSES})
    labels = ["C", "A", "E"]
    encoded = encoder.transform(labels)
    numpy.testing.assert_array_equal(encoded, [2, 0, 4])
    assert list(encoder.inverse_transform(encoded)) == labels


def test_calculate_metrics_perfect_and_imperfect_predictions():
    y_true = numpy.array([0, 0, 1, 1, 2, 2])
    y_pred_bad = numpy.array([0, 1, 1, 1, 2, 2])
    metrics_df = cze.calculate_metrics(
        {"train": (y_true, y_true), "val": (y_true, y_pred_bad)},
        ["A", "B", "C"],
    )
    assert list(metrics_df["climate_group"]) == ["A", "B", "C"]
    expected_cols = {f"{m}_{s}" for m in ("precision", "recall", "f1") for s in ("train", "val")}
    assert expected_cols <= set(metrics_df.columns)
    numpy.testing.assert_allclose(metrics_df["precision_train"], 1.0)
    numpy.testing.assert_allclose(metrics_df["precision_val"], [1.0, 2 / 3, 1.0])
    numpy.testing.assert_allclose(metrics_df["recall_val"], [0.5, 1.0, 1.0])


def test_calculate_metrics_handles_absent_class():
    y_true = numpy.array([0, 1, 0, 1])
    metrics_df = cze.calculate_metrics({"test": (y_true, y_true)}, ["A", "B", "C"])
    assert len(metrics_df) == 3
    assert metrics_df.loc[2, "recall_test"] == 0.0


def test_calculate_confusion_matrix():
    y_true = numpy.array([0, 0, 1, 2])
    y_pred = numpy.array([0, 1, 1, 2])
    conf = cze.calculate_confusion_matrix(y_true, y_pred, num_classes=4)
    assert conf.shape == (4, 4)
    assert conf[0, 0] == 1 and conf[0, 1] == 1
    assert numpy.trace(conf) == 3
    assert conf[3].sum() == 0


def test_parse_args_defaults():
    cfg = cze.parse_args([])
    assert cfg.model_path == Path("experiments/climate_zones/models/cz_model.pth")
    assert cfg.resolution == 1.0


def test_parse_args_config_and_cli_precedence(tmp_path, tutorial_config):
    tutorial_config.update({
        "exp_dir": str(tmp_path / "experiment"),
        "training_data_dir": str(tmp_path / "data"),
        "model_output_dir": str(tmp_path / "models"),
        "evaluation_dir": str(tmp_path / "results"),
        "resolution": 0.5,
    })
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(tutorial_config))
    args = ["--config-path", str(config_path)]
    cfg = cze.parse_args(args)
    assert cfg.exp_dir == tmp_path / "experiment"
    assert cfg.training_data_dir == tmp_path / "data"
    assert cfg.model_path == tmp_path / "models" / "cz_model.pth"
    assert cfg.stats_path == tmp_path / "models" / "stats.json"
    assert cfg.evaluation_dir == tmp_path / "results"
    assert cfg.resolution == 0.5

    cfg = cze.parse_args(args + [
        "--exp-dir", str(tmp_path / "other experiment"),
        "--model-output-dir", str(tmp_path / "other models"),
        "--training-datadir", str(tmp_path / "other data"),
        "--evaluation-dir", str(tmp_path / "other results"),
        "--resolution", "1.0",
    ])
    assert cfg.exp_dir == tmp_path / "other experiment"
    assert cfg.model_path == tmp_path / "other models" / "cz_model.pth"
    assert cfg.training_data_dir == tmp_path / "other data"
    assert cfg.evaluation_dir == tmp_path / "other results"
    assert cfg.resolution == 1.0


def test_parse_args_platform_and_artifact_fallbacks(tmp_path, tutorial_config):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(tutorial_config))
    cfg = cze.parse_args([
        "--config-path", str(config_path), "--exp-dir", str(tmp_path / "exp"),
        "--model-path", str(tmp_path / "custom.pth"),
        "--stats-path", str(tmp_path / "custom.json"),
    ])
    assert cfg.training_data_dir == tmp_path / "climate_zones" / "ml_ready"
    assert cfg.model_output_dir == tmp_path / "exp" / "models"
    assert cfg.evaluation_dir == tmp_path / "exp" / "evaluation"
    assert cfg.model_path == tmp_path / "custom.pth"
    assert cfg.stats_path == tmp_path / "custom.json"


@pytest.mark.parametrize("env_only", [False, True])
def test_evaluation_launcher_exports_arguments(tmp_path, env_only):
    script = Path(cze.__file__).with_name("run_climate_zones_evaluation_torch.sh")
    command = '''
conda() { printf 'conda:%s\\n' "$*"; }
python() {
    printf 'env:%s\\n' "$REPO_ROOT" "$EXP_DIR" "$TRAINING_DATADIR" "$MODEL_OUTPUT_DIR" "$CONDA_ENV"
    printf 'arg:%s\\n' "$@"
}
export -f conda python
bash "$@"
'''
    values = [str(tmp_path / name) for name in ("repo root", "experiment", "data", "models")]
    env = os.environ.copy()
    if env_only:
        env.update(zip(
            ("REPO_ROOT", "EXP_DIR", "TRAINING_DATADIR", "MODEL_OUTPUT_DIR", "CONDA_ENV"),
            [*values, "test_env"],
        ))
    args = [] if env_only else [*values, "test_env", "--resolution", "0.5"]
    result = subprocess.run(
        ["bash", "-c", command, "launcher-test", str(script), *args],
        check=True, capture_output=True, text=True, env=env,
    )
    for value in [*values, "test_env"]:
        assert f"env:{value}\n" in result.stdout
    assert "conda:activate test_env" in result.stdout
    assert "arg:--training-data-dir" in result.stdout
    assert "arg:--model-output-dir" in result.stdout
    if not env_only:
        assert "arg:--resolution\narg:0.5\n" in result.stdout



@pytest.mark.parametrize(
    "bad_args",
    [["--test-frac", "0.6", "--val-frac", "0.5"], ["--batch-size", "0"], ["--train-new-model"]],
)
def test_parse_args_rejects_invalid_args(bad_args):
    with pytest.raises(SystemExit):
        cze.parse_args(bad_args)


class FixedLogits(torch.nn.Module):
    """Model that returns the inputs as logits, so predictions are known."""

    def forward(self, x):
        return x


def test_predict_takes_argmax_across_batches():
    x = numpy.array([[0.1, 0.9, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 5.0], [0.0, 3.0, 1.0], [1.0, 0.0, 0.0]])
    y_pred = cze.predict(FixedLogits(), x, "cpu", batch_size=2)
    numpy.testing.assert_array_equal(y_pred, [1, 0, 2, 1, 0])


def test_predict_empty_input():
    assert cze.predict(FixedLogits(), numpy.empty((0, 3)), "cpu", batch_size=2).shape == (0,)


def save_model(model_path: Path, input_dim: int = 24) -> ClimateZoneClassifier:
    """Save a randomly initialised model in the same way as the training script."""
    torch.manual_seed(0)
    model = ClimateZoneClassifier(input_dim=input_dim, num_classes=len(CLASSES))
    torch.save(model, model_path)
    return model


def test_load_model_matches_saved_model(tmp_path):
    model_path = tmp_path / "cz_model.pth"
    saved_model = save_model(model_path)
    loaded_model, device = cze.load_model(model_path)
    assert not loaded_model.training
    x = torch.rand(5, 24)
    torch.testing.assert_close(loaded_model(x), saved_model(x))


def _write_inputs(tmp_path, zones_df, tutorial_config, training_data_dir):
    """Write config, stats and ML-ready CSV files for an end-to-end run."""
    csv_path = cze.get_ml_ready_path(tutorial_config, resolution=1.0, training_data_dir=training_data_dir)
    csv_path.parent.mkdir(parents=True)
    zones_df.to_csv(csv_path, index=False)

    predictors = cze.get_predictors(list(zones_df.columns))
    x = zones_df[predictors].to_numpy()
    stats = {
        "input_mean": x.mean(axis=0).tolist(),
        "input_scale": x.std(axis=0).tolist(),
        "target_classes": CLASSES,
    }
    config_path = tmp_path / "config.json"
    stats_path = tmp_path / "stats.json"
    config_path.write_text(json.dumps(tutorial_config))
    stats_path.write_text(json.dumps(stats))
    return config_path, stats_path


def test_main_with_torch_model(tmp_path, zones_df, tutorial_config):
    model_path = tmp_path / "cz_model.pth"
    save_model(model_path)
    eval_dir = tmp_path / "eval"
    train_data_dir = tmp_path / "ml_ready"
    config_path, stats_path = _write_inputs(tmp_path, zones_df, tutorial_config, train_data_dir)

    cze.main([
        "--config-path", str(config_path),
        "--stats-path", str(stats_path),
        "--model-path", str(model_path),
        "--training-data-dir", str(train_data_dir),
        "--evaluation-dir", str(eval_dir),
    ])

    metrics_path = eval_dir / "climate_zones_climate_group_metrics.csv"
    assert metrics_path.is_file()
    metrics_df = pandas.read_csv(metrics_path)
    assert list(metrics_df["climate_group"]) == CLASSES
    scores = metrics_df.drop(columns="climate_group")
    assert ((scores >= 0) & (scores <= 1)).all().all()
    for split_name in cze.SPLIT_NAMES:
        assert (eval_dir / f"climate_zones_climate_group_{split_name}.png").is_file()


def test_main_missing_data_raises(tmp_path, tutorial_config):
    config_path = tmp_path / "config.json"
    stats_path = tmp_path / "stats.json"
    config_path.write_text(json.dumps(tutorial_config))
    stats_path.write_text(json.dumps({"input_mean": [], "input_scale": [], "target_classes": []}))
    with pytest.raises(FileNotFoundError):
        cze.main(["--config-path", str(config_path), "--stats-path", str(stats_path)])
