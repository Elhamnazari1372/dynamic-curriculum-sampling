"""End-to-end runs on a tiny synthetic dataset, checking the logged weights against known values."""

import json

import pandas as pd
import pytest
import torch

from curriculum.config import load_dataset_source, load_run_config
from curriculum.data import VOCAB_SIZE, load_partitions
from curriculum.model import TinyGPT
from curriculum.train import per_example_loss, run


def test_pretrain_logs_known_weights(write_run_config):


    result = run(load_run_config(write_run_config()))
    log = pd.read_csv(result.log_path)
    assert log.step.tolist() == [0, 1, 2, 3, 4, 5]
    assert log.schedule_input.tolist() == [0, 0, 2, 2, 4, 4]
    assert log["weight:stories/easy"].tolist() == pytest.approx([1.0, 1.0, 0.8, 0.8, 0.6, 0.6])
    assert log["weight:stories/hard"].tolist() == pytest.approx([0.0, 0.0, 0.2, 0.2, 0.4, 0.4])

    assert log["count:stories/hard"].tolist()[:2] == [0, 0]
    assert (log["count:stories/easy"] + log["count:stories/hard"] == 8).all()
    assert result.checkpoint_path.exists()


def test_cursors_track_examples_read(write_run_config):

    result = run(load_run_config(write_run_config()))
    log = pd.read_csv(result.log_path)
    for key, size in (("stories/easy", 4), ("stories/hard", 3)):
        read = log[f"count:{key}"].cumsum()
        assert (log[f"next_index:{key}"] == read % size).all()
        assert (log[f"passes:{key}"] == read // size).all()

    state = json.loads((result.log_path.parent / "sampler_state.json").read_text(encoding="utf-8"))
    assert state["step"] == 6
    assert state["cursors"] == [int(log[f"next_index:{k}"].iloc[-1]) for k in ("stories/easy", "stories/hard")]


def test_same_seed_reproduces_the_run_exactly(write_run_config):
    first = run(load_run_config(write_run_config("first")))
    second = run(load_run_config(write_run_config("second", run={"name": "second", "output_dir": "runs/second"})))
    other = run(load_run_config(write_run_config("other", run={"name": "other", "output_dir": "runs/other", "seed": 1})))

    assert first.log_path.read_bytes() == second.log_path.read_bytes()
    first_model = torch.load(first.checkpoint_path, weights_only=True)
    second_model = torch.load(second.checkpoint_path, weights_only=True)
    assert all(torch.equal(first_model[k], second_model[k]) for k in first_model)
    assert first.log_path.read_bytes() != other.log_path.read_bytes()


def test_run_info_records_what_reproduction_needs(write_run_config, tmp_path):
    result = run(load_run_config(write_run_config()))
    info = json.loads((result.log_path.parent / "run_info.json").read_text(encoding="utf-8"))
    assert info["config"]["seed"] == 0
    assert info["config"]["deterministic"] is True
    assert info["config"]["schedule"]["update_interval"] == 2
    assert info["config"]["partitions"][0]["params"] == {"slope": -0.1, "intercept": 1.0}
    assert len(info["data_sha256"]["stories"]) == 64
    assert info["versions"]["torch"] == torch.__version__


def test_midtrain_reweights_from_training_loss(write_run_config):
    run(load_run_config(write_run_config("pretrain")))
    midtrain_path = write_run_config(
        "midtrain",
        run={"name": "midtrain", "output_dir": "runs/midtrain", "device": "cpu", "init_from": "runs/pretrain/model.pt"},
        schedule={"mode": "loss", "update_interval": 3, "total_steps": 6, "initial_loss": 2.0},
    )
    result = run(load_run_config(midtrain_path))
    log = pd.read_csv(result.log_path)


    assert log.schedule_input.tolist()[:3] == [2.0, 2.0, 2.0]
    assert log["weight:stories/easy"].tolist()[:3] == pytest.approx([0.8] * 3)

    window_mean = log.loss[:3].mean()
    assert log.schedule_input[3] == pytest.approx(window_mean)
    assert log["weight:stories/hard"][3] == pytest.approx(0.1 * window_mean)
    assert log["weight:stories/easy"][3] == pytest.approx(1.0 - 0.1 * window_mean)


def test_midtrain_measures_initial_loss_when_unset(write_run_config, synthetic_dataset):
    run(load_run_config(write_run_config("pretrain")))
    midtrain_path = write_run_config(
        "midtrain",
        run={"name": "midtrain", "output_dir": "runs/midtrain", "init_from": "runs/pretrain/model.pt"},
        schedule={"mode": "loss", "update_interval": 3, "total_steps": 6},
    )
    config = load_run_config(midtrain_path)
    result = run(config)
    log = pd.read_csv(result.log_path)
    info = json.loads((result.log_path.parent / "run_info.json").read_text(encoding="utf-8"))


    model = TinyGPT(VOCAB_SIZE, 16, d_model=16, n_layers=1, n_heads=2)
    model.load_state_dict(torch.load(config.init_from, weights_only=True))
    partitions = load_partitions(load_dataset_source(synthetic_dataset), ["easy", "hard"], seq_len=16)
    with torch.no_grad():
        means = [per_example_loss(model, torch.from_numpy(partitions[p][:8]).long()).mean() for p in ("easy", "hard")]
    expected = float(sum(means) / 2)

    assert info["initial_loss"]["measured"] is True
    assert info["initial_loss"]["value"] == pytest.approx(expected, rel=1e-6)
    assert log.schedule_input[:3].tolist() == pytest.approx([expected] * 3, rel=1e-6)
    assert log["weight:stories/hard"][0] == pytest.approx(0.1 * expected, rel=1e-6)

    first_read = log[["count:stories/easy", "count:stories/hard"]].iloc[0]
    assert log["next_index:stories/easy"][0] == first_read.iloc[0] % 4
    assert log["next_index:stories/hard"][0] == first_read.iloc[1] % 3


def test_configured_initial_loss_overrides_measurement(write_run_config):
    result = run(load_run_config(write_run_config(schedule={"mode": "loss", "initial_loss": 2.5})))
    info = json.loads((result.log_path.parent / "run_info.json").read_text(encoding="utf-8"))
    assert info["initial_loss"] == {"value": 2.5, "measured": False}
    assert pd.read_csv(result.log_path).schedule_input[0] == 2.5


def test_midtrain_starts_from_pretrained_weights(write_run_config):


    pretrain = run(load_run_config(write_run_config("pretrain")))
    frozen = write_run_config(
        "frozen",
        run={"name": "frozen", "output_dir": "runs/frozen", "seed": 99, "device": "cpu",
             "init_from": "runs/pretrain/model.pt"},
        training={"learning_rate": 0.0},
    )
    result = run(load_run_config(frozen))
    pretrained = torch.load(pretrain.checkpoint_path, weights_only=True)
    continued = torch.load(result.checkpoint_path, weights_only=True)
    assert pretrained.keys() == continued.keys()
    assert all(torch.equal(pretrained[k], continued[k]) for k in pretrained)

    scratch = write_run_config(
        "scratch", run={"name": "scratch", "output_dir": "runs/scratch", "seed": 99, "device": "cpu"},
        training={"learning_rate": 0.0},
    )
    fresh = torch.load(run(load_run_config(scratch)).checkpoint_path, weights_only=True)
    assert not all(torch.equal(pretrained[k], fresh[k]) for k in pretrained)
