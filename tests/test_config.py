"""Tests for loading the YAML run configuration."""

from pathlib import Path

import pytest

from glaciers.config import load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_load_parvati_config() -> None:
    """The Parvati config carries the paper's settings."""
    cfg = load_config(CONFIGS / "parvati.yaml")
    assert cfg.data.collection == "landsat-c2-l2"
    assert cfg.data.years == list(range(2013, 2022))
    assert cfg.preprocess.period_months == 3
    assert cfg.preprocess.registration == "none"
    assert cfg.preprocess.roi == (0, 800, 0, 800)
    assert cfg.sequences.patch_size == 50
    assert cfg.sequences.stride == 10
    assert cfg.split.n_test_scenes == 12
    assert cfg.model.enc_layers == 3
    assert cfg.train.batch_size == 100
    assert cfg.train.epochs == 40


def test_unknown_key_raises(tmp_path: Path) -> None:
    """A key the config does not know is an error, not silently ignored."""
    text = (CONFIGS / "parvati.yaml").read_text()
    path = tmp_path / "bad.yaml"
    path.write_text(text + "\nunknown_key: 1\n")
    with pytest.raises(ValueError, match="unknown_key"):
        load_config(path)
