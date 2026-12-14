from pathlib import Path

import numpy as np
import pytest

from curriculum.config import ConfigError, load_dataset_source, load_run_config
from curriculum.data import PAD, encode, load_partitions

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_repo_configs_load():
    pretrain = load_run_config(REPO_CONFIGS / "pretrain.yaml")
    midtrain = load_run_config(REPO_CONFIGS / "midtrain.yaml")
    assert [p.key for p in pretrain.partitions] == ["simplestories/easy", "simplestories/medium", "simplestories/hard"]
    assert pretrain.schedule.mode == "step"
    assert midtrain.schedule.mode == "loss"
    assert midtrain.init_from == pretrain.output_dir / "model.pt"


def test_run_config_resolves_paths_against_its_directory(write_run_config, tmp_path):
    config = load_run_config(write_run_config())
    assert config.output_dir == tmp_path / "runs" / "run"
    assert config.sources["stories"].path == tmp_path / "stories.parquet"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"schedule": {"mode": "epoch"}}, "schedule.mode must be one of"),
        ({"schedule": {"update_interval": 0}}, "must be at least 1"),
        ({"schedule": {"interval": 2}}, "unexpected keyword"),
        ({"training": {"batchsize": 8}}, "unexpected keyword"),
        ({"surprise": 1}, "unknown keys"),
        ({"run": {"name": "x", "output_dir": "y", "colour": "red"}}, "unknown keys"),
    ],
)
def test_invalid_run_configs(write_run_config, overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_run_config(write_run_config(**overrides))


def test_loss_mode_may_leave_initial_loss_unset(write_run_config):
    config = load_run_config(write_run_config(schedule={"mode": "loss"}))
    assert config.schedule.initial_loss is None


def test_unknown_partition_is_rejected(write_run_config, synthetic_dataset):
    datasets = {"stories": {"config_path": synthetic_dataset.name, "partitions": {"medium": {"func": "constant", "params": {"value": 1}}}}}
    with pytest.raises(ConfigError, match="no partition 'medium'"):
        load_run_config(write_run_config(datasets=datasets))


def test_bad_weight_function_is_rejected(write_run_config, synthetic_dataset):
    datasets = {"stories": {"config_path": synthetic_dataset.name, "partitions": {"easy": {"func": "exp", "params": {"a": 1}}}}}
    with pytest.raises(ConfigError, match="bad parameters for 'exp'"):
        load_run_config(write_run_config(datasets=datasets))


def test_partitions_not_listed_in_the_run_are_left_out(write_run_config, synthetic_dataset):
    datasets = {"stories": {"config_path": synthetic_dataset.name, "partitions": {"hard": {"func": "constant", "params": {"value": 1}}}}}
    config = load_run_config(write_run_config(datasets=datasets))
    assert [p.key for p in config.partitions] == ["stories/hard"]


def test_encode_pads_and_truncates():
    encoded = encode(["ab", "abcdefg"], seq_len=4)
    assert encoded.dtype == np.uint8
    assert encoded.tolist() == [[97, 98, PAD, PAD, PAD], [97, 98, 99, 100, 101]]


def test_load_partitions_applies_bounds(synthetic_dataset):
    source = load_dataset_source(synthetic_dataset)
    partitions = load_partitions(source, ["easy", "hard"], seq_len=32)
    decode = lambda rows: [bytes(r[r != PAD]).decode() for r in rows]

    assert decode(partitions["easy"]) == ["one", "two two", "three", "four four four"]
    assert decode(partitions["hard"]) == ["five", "six six", "seven seven seven seven"]


def test_empty_partition_is_an_error(synthetic_dataset, tmp_path):
    text = synthetic_dataset.read_text(encoding="utf-8").replace("min: 5.0", "min: 50.0")
    path = tmp_path / "empty.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="matches no rows"):
        load_partitions(load_dataset_source(path), ["hard"], seq_len=8)
