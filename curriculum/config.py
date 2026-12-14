"""Load and validate run and dataset configs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import functions
from .schedule import MODES


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class PartitionFilter:
    """Rows whose ``column`` value is in ``[min, max)``. A missing bound is open."""

    column: str
    min: float | None = None
    max: float | None = None


@dataclass(frozen=True)
class DatasetSource:
    path: Path
    text_column: str
    partitions: dict[str, PartitionFilter]
    url: str | None = None


@dataclass(frozen=True)
class PartitionSchedule:
    dataset: str
    partition: str
    func: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.partition}"


@dataclass(frozen=True)
class ScheduleConfig:
    mode: str
    update_interval: int
    total_steps: int


    initial_loss: float | None = None


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 32
    seq_len: int = 256
    learning_rate: float = 3e-4
    log_every: int = 100


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4


@dataclass(frozen=True)
class RunConfig:
    name: str
    output_dir: Path
    schedule: ScheduleConfig
    training: TrainingConfig
    model: ModelConfig
    sources: dict[str, DatasetSource]
    partitions: list[PartitionSchedule]
    seed: int = 0
    device: str = "auto"

    deterministic: bool = True
    init_from: Path | None = None


def load_run_config(path: str | Path) -> RunConfig:
    """Load a run config. Relative paths in it are resolved against its directory."""
    path = Path(path)
    data = _read_yaml(path)
    base = path.parent
    _check_keys(data, {"run", "schedule", "training", "model", "datasets"}, {"run", "schedule", "datasets"}, str(path))

    run = dict(data["run"])
    _check_keys(
        run, {"name", "output_dir", "seed", "device", "deterministic", "init_from"}, {"name", "output_dir"}, "run"
    )
    schedule = _build(ScheduleConfig, data["schedule"], "schedule")
    _validate_schedule(schedule)
    training = _build(TrainingConfig, data.get("training") or {}, "training")
    model = _build(ModelConfig, data.get("model") or {}, "model")

    sources: dict[str, DatasetSource] = {}
    partitions: list[PartitionSchedule] = []
    datasets = data["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise ConfigError("datasets must list at least one dataset")
    for dataset, entry in datasets.items():
        where = f"datasets.{dataset}"
        _check_keys(entry, {"config_path", "partitions"}, {"config_path", "partitions"}, where)
        source = load_dataset_source(base / entry["config_path"])
        sources[dataset] = source
        if not entry["partitions"]:
            raise ConfigError(f"{where}.partitions is empty")
        for partition, spec in entry["partitions"].items():
            partitions.append(_partition_schedule(dataset, partition, spec, source, f"{where}.partitions.{partition}"))

    init_from = run.get("init_from")
    return RunConfig(
        name=run["name"],
        output_dir=base / run["output_dir"],
        schedule=schedule,
        training=training,
        model=model,
        sources=sources,
        partitions=partitions,
        seed=run.get("seed", 0),
        device=run.get("device", "auto"),
        deterministic=run.get("deterministic", True),
        init_from=base / init_from if init_from else None,
    )


def load_dataset_source(path: str | Path) -> DatasetSource:
    """Load a dataset config. Its relative ``path`` is resolved against its directory."""
    path = Path(path)
    data = _read_yaml(path)
    _check_keys(data, {"path", "url", "text_column", "partitions"}, {"path", "text_column", "partitions"}, str(path))
    if not data["partitions"]:
        raise ConfigError(f"{path}: partitions is empty")
    partitions = {
        name: _build(PartitionFilter, spec, f"{path}: partitions.{name}") for name, spec in data["partitions"].items()
    }
    return DatasetSource(
        path=path.parent / data["path"],
        text_column=data["text_column"],
        partitions=partitions,
        url=data.get("url"),
    )


def _partition_schedule(
    dataset: str, partition: str, spec: Any, source: DatasetSource, where: str
) -> PartitionSchedule:
    if partition not in source.partitions:
        raise ConfigError(f"{where}: dataset defines no partition {partition!r}; it has {sorted(source.partitions)}")
    _check_keys(spec, {"func", "params"}, {"func"}, where)
    params = spec.get("params") or {}
    try:
        functions.build(spec["func"], params)
    except ValueError as error:
        raise ConfigError(f"{where}: {error}") from None
    return PartitionSchedule(dataset, partition, spec["func"], params)


def _validate_schedule(schedule: ScheduleConfig) -> None:
    if schedule.mode not in MODES:
        raise ConfigError(f"schedule.mode must be one of {MODES}, got {schedule.mode!r}")
    if schedule.update_interval < 1 or schedule.total_steps < 1:
        raise ConfigError("schedule.update_interval and schedule.total_steps must be at least 1")


def _read_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    return data


def _check_keys(data: Any, allowed: set[str], required: set[str], where: str) -> None:
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {data!r}")
    unknown = set(data) - allowed
    missing = required - set(data)
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    if missing:
        raise ConfigError(f"{where}: missing keys {sorted(missing)}")


def _build(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {data!r}")
    try:
        return cls(**data)
    except TypeError as error:
        raise ConfigError(f"{where}: {error}") from None
