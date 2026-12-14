"""Turn weight functions into normalized weights, and sample partitions from them."""

from __future__ import annotations

import math
from statistics import fmean
from typing import Mapping

import numpy as np

from .functions import WeightFunction

MODES = ("step", "loss")


def normalize(raw: Mapping[str, float]) -> dict[str, float]:
    """Clip negative weights to zero and scale the rest to sum to one."""
    for name, value in raw.items():
        if not math.isfinite(value):
            raise ValueError(f"weight for {name!r} is {value}")
    clipped = {name: max(value, 0.0) for name, value in raw.items()}
    total = sum(clipped.values())
    if total <= 0:
        raise ValueError(f"every partition weight is zero or negative: {dict(raw)}")
    return {name: value / total for name, value in clipped.items()}


class WeightSchedule:
    """Evaluates every partition's weight function at the same input and normalizes the results together."""

    def __init__(self, functions: Mapping[str, WeightFunction]) -> None:
        if not functions:
            raise ValueError("a schedule needs at least one partition")
        self.functions = dict(functions)

    @property
    def names(self) -> list[str]:
        return list(self.functions)

    def weights(self, x: float) -> dict[str, float]:
        return normalize({name: f(x) for name, f in self.functions.items()})


class CurriculumSampler:
    """Chooses each example's partition by weight, re-weighting every ``update_interval`` steps.

    Within a partition, examples are read in order from a cursor, wrapping back
    to the first example after the last.

    The schedule input is fixed between updates. In step mode it is the step at
    which the weights were last updated. In loss mode it is the mean training loss
    recorded since the previous update, or ``initial_loss`` before any is recorded.
    """

    def __init__(
        self,
        schedule: WeightSchedule,
        partition_sizes: Mapping[str, int],
        mode: str,
        update_interval: int,
        rng: np.random.Generator,
        initial_loss: float | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if update_interval < 1:
            raise ValueError("update_interval must be at least 1")
        if mode == "loss" and initial_loss is None:
            raise ValueError("loss mode needs an initial_loss")
        missing = [name for name in schedule.names if partition_sizes.get(name, 0) < 1]
        if missing:
            raise ValueError(f"partitions with no examples: {missing}")

        self.schedule = schedule
        self.names = schedule.names
        self.mode = mode
        self.update_interval = update_interval
        self.step = 0
        self._rng = rng
        self._sizes = np.array([partition_sizes[name] for name in self.names], dtype=np.int64)
        self._losses: list[float] = []


        self.cursors = np.zeros(len(self.names), dtype=np.int64)
        self.passes = np.zeros(len(self.names), dtype=np.int64)
        self.schedule_input = 0.0 if mode == "step" else float(initial_loss)
        self._apply(self.schedule_input)

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw a batch for the current step and advance to the next step.

        Returns the index into ``names`` of each example's partition, and each
        example's index within its partition. Examples from the same partition
        appear in the batch in reading order.
        """
        if self.step > 0 and self.step % self.update_interval == 0:
            self._update()
        partitions = self._rng.choice(len(self.names), size=batch_size, p=self._probabilities)
        examples = np.empty(batch_size, dtype=np.int64)
        for p, count in enumerate(np.bincount(partitions, minlength=len(self.names))):
            if count:
                position = self.cursors[p] + np.arange(count)
                examples[partitions == p] = position % self._sizes[p]
                self.passes[p] += (self.cursors[p] + count) // self._sizes[p]
                self.cursors[p] = (self.cursors[p] + count) % self._sizes[p]
        self.step += 1
        return partitions, examples

    def state_dict(self) -> dict:
        """Everything needed to continue sampling exactly where this sampler is."""
        return {
            "names": list(self.names),
            "step": self.step,
            "schedule_input": self.schedule_input,
            "losses": list(self._losses),
            "cursors": self.cursors.tolist(),
            "passes": self.passes.tolist(),
            "rng": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        if state["names"] != self.names:
            raise ValueError(f"state is for partitions {state['names']}, not {self.names}")
        self.step = state["step"]
        self._losses = list(state["losses"])
        self.cursors = np.array(state["cursors"], dtype=np.int64)
        self.passes = np.array(state["passes"], dtype=np.int64)
        self._rng.bit_generator.state = state["rng"]
        self._apply(state["schedule_input"])

    def record_loss(self, loss: float) -> None:
        """Report the training loss of the step just taken. Only loss mode uses it."""
        if self.mode == "loss":
            self._losses.append(float(loss))

    def _update(self) -> None:
        if self.mode == "step":
            self._apply(float(self.step))
        elif self._losses:
            self._apply(fmean(self._losses))
            self._losses.clear()

    def _apply(self, x: float) -> None:
        self.schedule_input = x
        self.weights = self.schedule.weights(x)
        self._probabilities = np.array([self.weights[name] for name in self.names])
