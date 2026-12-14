from pathlib import Path

import pandas as pd
import pytest
import yaml


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    """Write a small parquet file and a dataset config splitting it by ``grade``.

    Partitions: easy has grades 1 and 2 (4 rows), hard has grades 5 and 6 (3 rows).
    The grade 3 row belongs to neither.
    """
    rows = [
        ("one", 1.0),
        ("two two", 1.5),
        ("three", 2.0),
        ("four four four", 2.9),
        ("middle", 3.0),
        ("five", 5.0),
        ("six six", 5.5),
        ("seven seven seven seven", 6.0),
    ]
    pd.DataFrame(rows, columns=["story", "grade"]).to_parquet(tmp_path / "stories.parquet")
    config = {
        "path": "stories.parquet",
        "text_column": "story",
        "partitions": {
            "easy": {"column": "grade", "max": 3.0},
            "hard": {"column": "grade", "min": 5.0},
        },
    }
    path = tmp_path / "dataset.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


@pytest.fixture
def write_run_config(tmp_path: Path, synthetic_dataset: Path):
    """Return a function that writes a tiny run config, with overrides, and returns its path."""

    def write(name: str = "run", **overrides) -> Path:
        config = {
            "run": {"name": name, "output_dir": f"runs/{name}", "seed": 0, "device": "cpu"},
            "schedule": {"mode": "step", "update_interval": 2, "total_steps": 6},
            "training": {"batch_size": 8, "seq_len": 16, "learning_rate": 0.001, "log_every": 100},
            "model": {"d_model": 16, "n_layers": 1, "n_heads": 2},
            "datasets": {
                "stories": {
                    "config_path": synthetic_dataset.name,
                    "partitions": {
                        "easy": {"func": "linear", "params": {"slope": -0.1, "intercept": 1.0}},
                        "hard": {"func": "linear", "params": {"slope": 0.1, "intercept": 0.0}},
                    },
                }
            },
        }
        for section, values in overrides.items():
            if isinstance(values, dict) and isinstance(config.get(section), dict):
                config[section] = {**config[section], **values}
            else:
                config[section] = values
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return path

    return write
