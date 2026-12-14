"""Weight functions that a curriculum config refers to by name."""

from __future__ import annotations

import bisect
import inspect
import math
from typing import Any, Callable, Mapping

WeightFunction = Callable[[float], float]

_BUILDERS: dict[str, Callable[..., WeightFunction]] = {}


def _register(name: str) -> Callable[[Callable[..., WeightFunction]], Callable[..., WeightFunction]]:
    def decorator(builder: Callable[..., WeightFunction]) -> Callable[..., WeightFunction]:
        _BUILDERS[name] = builder
        return builder

    return decorator


@_register("constant")
def constant(value: float) -> WeightFunction:
    return lambda x: value


@_register("linear")
def linear(slope: float, intercept: float) -> WeightFunction:
    """intercept + slope * x"""
    return lambda x: intercept + slope * x


@_register("exp")
def exponential(a: float, b: float) -> WeightFunction:
    """a * exp(b * x)"""
    return lambda x: a * math.exp(b * x)


@_register("cos")
def cosine(amplitude: float, period: float, offset: float = 0.0, phase: float = 0.0) -> WeightFunction:
    """offset + amplitude * cos(2 * pi * x / period + phase)"""
    if period <= 0:
        raise ValueError("period must be positive")
    return lambda x: offset + amplitude * math.cos(2 * math.pi * x / period + phase)


@_register("keypoints")
def keypoints(points: Mapping[float, float]) -> WeightFunction:
    """Linear interpolation between (x, weight) points, holding the end values beyond them."""
    if not points:
        raise ValueError("keypoints needs at least one point")
    items = sorted((float(x), float(y)) for x, y in points.items())
    xs = [x for x, _ in items]
    ys = [y for _, y in items]
    if len(set(xs)) != len(xs):
        raise ValueError("keypoints has duplicate x values")

    def interpolate(x: float) -> float:
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = bisect.bisect_right(xs, x)
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    return interpolate


def available() -> list[str]:
    return sorted(_BUILDERS)


def build(name: str, params: Mapping[str, Any] | None = None) -> WeightFunction:
    """Construct the named weight function, rejecting unknown names and bad parameters."""
    if name not in _BUILDERS:
        raise ValueError(f"unknown weight function {name!r}; choose from {', '.join(available())}")
    builder = _BUILDERS[name]
    params = dict(params or {})
    signature = inspect.signature(builder)
    try:
        signature.bind(**params)
    except TypeError as error:
        raise ValueError(f"bad parameters for {name!r}: {error}; expected {_describe(signature)}") from None
    for key, value in params.items():
        if not _is_numeric(value):
            raise ValueError(f"parameter {key!r} of {name!r} must be numeric, got {value!r}")
    return builder(**params)


def _is_numeric(value: Any) -> bool:
    if isinstance(value, Mapping):
        return all(_is_numeric(k) and _is_numeric(v) for k, v in value.items())
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _describe(signature: inspect.Signature) -> str:
    return "(" + ", ".join(str(p) for p in signature.parameters.values()) + ")"
