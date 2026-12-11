import textwrap

import pytest

from swiftspad.config import DEFAULT_CONFIG, load_config, parse_value


def test_values_from_the_command_line():
    assert parse_value("1e-4") == pytest.approx(1e-4)
    assert parse_value("8") == 8
    assert parse_value("[64, 128]") == [64, 128]
    assert parse_value("null") is None
    assert parse_value("true") is True
    assert parse_value("unet") == "unet"
    assert parse_value("{name: unet, depths: [8]}") == {"name": "unet", "depths": [8]}


def test_defaults_and_overrides():
    cfg = load_config(None, ["train.epochs=3", "frontend.channels=8"])
    assert cfg["train"]["epochs"] == 3 and cfg["frontend"] == {"type": "swiftspad", "channels": 8}
    assert cfg["train"]["lr"] == DEFAULT_CONFIG["train"]["lr"]


def test_base_configs_and_delete(tmp_path):
    (tmp_path / "base.yaml").write_text(textwrap.dedent("""
        experiment: base
        backbone: {name: unet, depths: [8, 16]}
        train: {epochs: 7}
    """))
    (tmp_path / "child.yaml").write_text(textwrap.dedent("""
        _base_: base.yaml
        experiment: child
        backbone:
          _delete_: true
          name: other
          width: 3
    """))
    cfg = load_config(str(tmp_path / "child.yaml"))
    assert cfg["experiment"] == "child"
    assert cfg["train"]["epochs"] == 7
    assert cfg["backbone"] == {"name": "other", "width": 3}


def test_shipped_configs_load(repo_root):
    for path in list((repo_root / "configs").glob("*.yaml")) + list((repo_root / "examples").glob("*.yaml")):
        cfg = load_config(str(path))
        assert "_base_" not in cfg and cfg["data"]["train"] is not None, path
