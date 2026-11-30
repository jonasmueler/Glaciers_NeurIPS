"""Tests for the command line: help text and the whole pipeline on synthetic scenes."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from glaciers import cli
from glaciers.config import DataConfig
from glaciers.download import Scene, save_scenes

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_download(cfg: DataConfig, out_dir: Path) -> int:
    """Writes one synthetic scene per month for the configured years."""
    rows, cols = np.mgrid[0:80, 0:220].astype(np.float32)
    pattern = np.exp(-((rows - 40) ** 2 + (cols - 110) ** 2) / (2 * 30.0**2))
    scenes = []
    for year in cfg.years:
        for month in range(1, 13):
            bands = np.full((7, 80, 220), 0.1, dtype=np.float32)
            bands[2] = 0.3 + 0.5 * pattern + 0.01 * month
            scenes.append(Scene(np.datetime64(f"{year}-{month:02d}-15"), bands))
    save_scenes(scenes, out_dir)
    return len(scenes)


def _config(tmp_path: Path) -> Path:
    """A small config: four years, 60 x 200 px crop, tiny ConvLSTM, one epoch."""
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    cfg["data"]["years"] = [2013, 2014, 2015, 2016]
    cfg["preprocess"]["roi"] = [0, 60, 0, 200]
    cfg["split"]["n_test_scenes"] = 8
    cfg["split"]["val_col_start"] = 150
    cfg["model"]["name"] = "convlstm"
    cfg["model"]["convlstm_hidden"] = [2, 2, 2, 2, 2, 2]
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    """The help text lists the four commands."""
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    text = capsys.readouterr().out
    for command in ("download", "preprocess", "train", "evaluate"):
        assert command in text


def test_cli_pipeline_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Download, preprocess, train and evaluate run in a row and write their outputs."""
    monkeypatch.setattr(cli, "download", _synthetic_download)
    config, root = str(_config(tmp_path)), str(tmp_path / "data")
    common = ["--config", config, "--data-root", root]
    assert cli.main(["download", *common]) == 0
    assert cli.main(["preprocess", *common, "--split", "temporal"]) == 0
    report = json.loads((tmp_path / "data/processed/none/temporal_report.json").read_text())
    assert report["split"]["n_train"] > 0 and report["split"]["n_test"] > 0
    assert cli.main(["train", *common, "--split", "temporal", "--seed", "0"]) == 0
    assert cli.main(["evaluate", *common, "--split", "temporal", "--model", "persistence"]) == 0
    for run_dir in ("runs/none/temporal/convlstm/seed0", "runs/none/temporal/persistence"):
        metrics = json.loads((tmp_path / "data" / run_dir / "metrics.json").read_text())
        assert set(metrics) >= {"mse", "mae"}
        assert np.isfinite(metrics["mse"])
