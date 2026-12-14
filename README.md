# Dynamic Curriculum Sampling for Language Model Training

A configurable PyTorch pipeline for changing the proportions of training examples drawn from multiple datasets and partitions over the course of language-model training. The project demonstrates step-based and loss-adaptive curricula using a compact causal transformer.

## Features

- Configurable sampling distributions across multiple datasets and difficulty partitions.
- Step-based and loss-based weight schedules.
- Constant, linear, exponential, cosine and piecewise-linear weight functions.
- Global weight normalization, exclusion of unspecified partitions, and deterministic sampling.
- Sequential partition cursors with wraparound; no partition runs out of examples.
- Two-stage training with checkpoint initialization, detailed per-partition logs and visualizations.
- Sampler state export, experiment metadata and regression tests.

## Sampling policy

At each update, evaluate the weight function for every configured partition using the current training step or recent mean training loss. Clamp negative weights to zero, reject an all-zero distribution, and normalize the remaining weights:

```text
p_i(x) = max(0, w_i(x)) / sum_j max(0, w_j(x))
```

Each example's partition is drawn from this categorical distribution. The sampler advances its cursor in the selected partition and wraps around when it reaches the end. The intended weights are held fixed between updates and represent fractions of examples, not fractions of tokens.

In loss mode, the initial input can be specified in the config or measured on the initial model. Subsequent updates use the mean training loss over the preceding update window.

## Installation

Python 3.10+ (tested with Python 3.11). Install CPU or CUDA PyTorch appropriate to your environment, then:

```bash
python -m venv .venv
# Activate the environment before installation.
python -m pip install -e ".[dev]"
```

## Dataset

The demonstration uses SimpleStories, separated into easy, medium and hard partitions by Flesch-Kincaid grade. See [data/README.md](data/README.md) for the original download source and preparation instructions. The file is downloaded automatically by the provided dataset config.

The compact test shard is used here as training input for a sampling demonstration, not as a held-out evaluation benchmark. Raw data and model checkpoints are not committed.

## Quick start

Run a quick CPU integration check:

```bash
python -m curriculum.train configs/pretrain.yaml configs/midtrain.yaml --steps 50 --device cpu
```

Run the full configuration:

```bash
python -m curriculum.train configs/pretrain.yaml configs/midtrain.yaml
python -m curriculum.plot runs/pretrain/log.csv --window 100
python -m curriculum.plot runs/midtrain/log.csv --window 50
```

The first stage uses a step-based difficulty schedule, and the second initializes from its checkpoint and adjusts weights based on training loss.

## Example configuration

```yaml
schedule:
  mode: step
  update_interval: 100
  total_steps: 3000

datasets:
  simplestories:
    config_path: datasets/simplestories.yaml
    partitions:
      easy:
        func: keypoints
        params: {points: {0: 0.7, 1000: 0.5, 3000: 0.1}}
      medium:
        func: linear
        params: {intercept: 0.2, slope: 0.0000667}
      hard:
        func: exp
        params: {a: 0.1, b: 0.000536}
```

All relative paths resolve against the relevant config file. The corresponding complete run and dataset configurations are in `configs/`.

## Example results

The included logs and figures come from a prior run of the same supplied configuration: a four-layer, 128-dimensional transformer, batch size 32, sequence length 256. Both stages were run on a single CUDA GPU; the plots illustrate how actual sample proportions follow the intended distributions.

| Training phase | Steps | Initial training loss | Final training loss |
|---|---:|---:|---:|
| Step-based pretraining | 3,000 | 5.8382 | 1.0631 |
| Loss-adaptive midtraining | 1,500 | 1.0069 | 0.9471 |

These are observed training losses, not held-out quality metrics or evidence that curriculum training outperforms a baseline.

**Step-based pretraining**

![Step curriculum and partition loss](examples/pretrain/weights.png)

**Loss-adaptive midtraining**

![Loss curriculum and partition loss](examples/midtrain/weights.png)

Full numeric logs are in [examples/pretrain/log.csv](examples/pretrain/log.csv) and [examples/midtrain/log.csv](examples/midtrain/log.csv).

## Reproducibility and outputs

Every run writes a CSV log, model checkpoint, resolved configuration and environment metadata, dataset and initialization-checkpoint hashes, and sampler state to `runs/<name>/`. Each step records the schedule input, intended weights, actual partition counts, mean per-partition loss, reading cursor and wrap count. Python, NumPy and PyTorch are seeded; deterministic kernels are enabled by default. Exact reproducibility requires compatible hardware and library versions.

## Repository structure

```text
curriculum/            Config, data loading, schedules, sampler, model and training
configs/               Step-based and loss-based example configurations
data/README.md          Original dataset download instructions
examples/              Demonstration logs and figures
tests/                 Unit and end-to-end tests on synthetic data
.github/workflows/     CPU continuous integration
```

## Tests

```bash
pytest -q
```

The tests use synthetic data and do not require downloading SimpleStories.

## Limitations

The model is intentionally small and designed to validate curriculum sampling. The system currently supports single-process CPU or GPU training and example-weighted sampling. The sampler supports state restoration, but exact end-to-end checkpoint resume (including optimizer state), multi-GPU training, and token-proportional scheduling are not implemented.
