"""Train with curriculum-weighted sampling, logging intended against actual proportions.

Run one or more configs in order, e.g. pretraining then midtraining:
    python -m curriculum.train configs/pretrain.yaml configs/midtrain.yaml
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import RunConfig, load_run_config
from .data import PAD, VOCAB_SIZE, load_partitions
from .functions import build
from .model import TinyGPT
from .schedule import CurriculumSampler, WeightSchedule


@dataclass(frozen=True)
class RunResult:
    log_path: Path
    checkpoint_path: Path
    final_loss: float


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int, deterministic: bool) -> None:
    """Seed every random number generator and, if asked, force deterministic kernels."""

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False


def run(config: RunConfig) -> RunResult:
    seed_everything(config.seed, config.deterministic)
    device = resolve_device(config.device)
    keys = [p.key for p in config.partitions]
    training = config.training

    examples = _load_examples(config)
    sizes = {key: len(examples[key]) for key in keys}


    data = torch.from_numpy(np.concatenate([examples[key] for key in keys])).to(device=device, dtype=torch.long)
    offsets = np.cumsum([0] + [sizes[key] for key in keys[:-1]])

    model = TinyGPT(VOCAB_SIZE, training.seq_len, **dataclasses.asdict(config.model)).to(device)
    if config.init_from is not None:
        model.load_state_dict(torch.load(config.init_from, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=training.learning_rate)

    initial_loss = config.schedule.initial_loss
    initial_loss_measured = config.schedule.mode == "loss" and initial_loss is None
    if initial_loss_measured:
        starts = [data[offset : offset + min(training.batch_size, sizes[key])] for key, offset in zip(keys, offsets)]
        initial_loss = measure_initial_loss(model, starts)

    schedule = WeightSchedule({p.key: build(p.func, p.params) for p in config.partitions})
    sampler = CurriculumSampler(
        schedule,
        sizes,
        config.schedule.mode,
        config.schedule.update_interval,
        np.random.default_rng(config.seed),
        initial_loss,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.output_dir / "log.csv"
    checkpoint_path = config.output_dir / "model.pt"
    info = _run_info(config, device)
    if config.schedule.mode == "loss":
        info["initial_loss"] = {"value": initial_loss, "measured": initial_loss_measured}
    _write_json(config.output_dir / "run_info.json", info)
    print(f"[{config.name}] {device}, seed {config.seed}, {config.schedule.mode} mode, partitions: "
          + ", ".join(f"{key} ({sizes[key]})" for key in keys))
    if config.schedule.mode == "loss":
        print(f"[{config.name}] initial loss {initial_loss:.4f} ({'measured' if initial_loss_measured else 'from config'})")

    loss_value = float("nan")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["step", "schedule_input", "loss"]
            + [f"weight:{key}" for key in keys]
            + [f"count:{key}" for key in keys]
            + [f"loss:{key}" for key in keys]
            + [f"next_index:{key}" for key in keys]
            + [f"passes:{key}" for key in keys]
        )
        for step in range(config.schedule.total_steps):
            partitions, indices = sampler.sample(training.batch_size)
            rows = torch.from_numpy(offsets[partitions] + indices).to(device)
            loss, per_example = _train_step(model, optimizer, data[rows])
            loss_value = loss.item()
            sampler.record_loss(loss_value)


            counts = np.bincount(partitions, minlength=len(keys))
            loss_sums = np.bincount(partitions, weights=per_example.cpu().numpy(), minlength=len(keys))
            partition_losses = [s / c if c else "" for s, c in zip(loss_sums, counts)]
            writer.writerow(
                [step, sampler.schedule_input, loss_value]
                + [sampler.weights[key] for key in keys]
                + counts.tolist()
                + partition_losses
                + sampler.cursors.tolist()
                + sampler.passes.tolist()
            )
            if step % training.log_every == 0 or step == config.schedule.total_steps - 1:
                weights = " ".join(f"{key.split('/')[-1]}={sampler.weights[key]:.3f}" for key in keys)
                print(f"[{config.name}] step {step:>6}  input {sampler.schedule_input:9.3f}  "
                      f"loss {loss_value:.3f}  weights {weights}")

    torch.save(model.state_dict(), checkpoint_path)
    _write_json(config.output_dir / "sampler_state.json", sampler.state_dict())
    return RunResult(log_path, checkpoint_path, loss_value)


def _load_examples(config: RunConfig) -> dict[str, np.ndarray]:
    examples = {}
    for dataset, source in config.sources.items():
        names = [p.partition for p in config.partitions if p.dataset == dataset]
        for name, array in load_partitions(source, names, config.training.seq_len).items():
            examples[f"{dataset}/{name}"] = array
    return examples


def measure_initial_loss(model: TinyGPT, partition_batches: list[torch.Tensor]) -> float:
    """Mean loss over the given batches, one per partition, with every partition counting equally."""
    with torch.no_grad():
        return float(torch.stack([per_example_loss(model, batch).mean() for batch in partition_batches]).mean())


def per_example_loss(model: TinyGPT, batch: torch.Tensor) -> torch.Tensor:
    """Each example's mean next-token loss, ignoring padding."""
    inputs, targets = batch[:, :-1], batch[:, 1:]
    logits = model(inputs)
    token_loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=PAD, reduction="none"
    ).view(targets.shape)
    mask = targets != PAD


    return (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def _train_step(
    model: TinyGPT, optimizer: torch.optim.Optimizer, batch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Take one optimizer step. Returns the batch loss and each example's detached loss."""
    per_example = per_example_loss(model, batch)
    loss = per_example.mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.detach(), per_example.detach()


def _run_info(config: RunConfig, device: torch.device) -> dict:
    """Record what is needed to reproduce the run."""
    return {
        "config": _jsonable(dataclasses.asdict(config)),
        "data_sha256": {name: _sha256(source.path) for name, source in config.sources.items()},
        "init_from_sha256": _sha256(config.init_from) if config.init_from else None,
        "command": sys.argv,
        "git_commit": _git_commit(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
        },
    }


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="+", type=Path, help="run configs, executed in order")
    parser.add_argument("--steps", type=int, help="override total_steps in every config")
    parser.add_argument("--device", help="override the device in every config, e.g. cpu or cuda")
    args = parser.parse_args()

    for path in args.configs:
        config = load_run_config(path)
        if args.steps is not None:
            config = dataclasses.replace(config, schedule=dataclasses.replace(config.schedule, total_steps=args.steps))
        if args.device is not None:
            config = dataclasses.replace(config, device=args.device)
        result = run(config)
        print(f"[{config.name}] final loss {result.final_loss:.3f}; log {result.log_path}; "
              f"checkpoint {result.checkpoint_path}")


if __name__ == "__main__":
    main()
