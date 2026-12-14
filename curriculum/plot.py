"""Plot intended weights against sampled proportions, and loss per partition, from a run log.

    python -m curriculum.plot runs/pretrain/log.csv --window 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def plot(log_path: Path, out_path: Path, window: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if log_path.stat().st_size == 0:
        raise ValueError(f"{log_path} is empty; the run probably failed before its first step")
    log = pd.read_csv(log_path)
    keys = [c.removeprefix("weight:") for c in log.columns if c.startswith("weight:")]
    if len(keys) > len(SERIES):
        raise ValueError(f"can plot at most {len(SERIES)} partitions, got {len(keys)}")
    batch_size = log[[f"count:{k}" for k in keys]].sum(axis=1)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, facecolor=SURFACE)
    for slot, key in enumerate(keys):
        color, label = SERIES[slot], key.split("/")[-1]
        sampled = log[f"count:{key}"].rolling(window).sum() / batch_size.rolling(window).sum()
        top.plot(log.step, log[f"weight:{key}"], color=color, lw=2, label=f"{label} intended")
        top.plot(log.step, sampled, color=color, lw=1, ls=(0, (2, 2)), label=f"{label} sampled")
        partition_loss = pd.to_numeric(log[f"loss:{key}"], errors="coerce").rolling(window, min_periods=1).mean()
        bottom.plot(log.step, partition_loss, color=color, lw=2, label=label)

    top.set_ylabel("Proportion of examples", color=SECONDARY_INK)
    top.set_title(f"Intended weights against sampled proportions (rolling {window} steps)", color=INK, loc="left")
    bottom.set_ylabel("Training loss", color=SECONDARY_INK)
    bottom.set_xlabel("Step", color=SECONDARY_INK)
    bottom.set_title(f"Training loss per partition (rolling {window} steps)", color=INK, loc="left")
    for ax in (top, bottom):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, lw=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
        for spine in ax.spines.values():
            spine.set_color(AXIS)
        ax.legend(frameon=False, labelcolor=SECONDARY_INK, ncol=len(keys), fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path, help="defaults to weights.png beside the log")
    parser.add_argument("--window", type=int, default=100, help="steps to average sampled proportions over")
    args = parser.parse_args()
    out = args.out or args.log.with_name("weights.png")
    plot(args.log, out, args.window)
    print(f"Plot saved to {out}")


if __name__ == "__main__":
    main()
