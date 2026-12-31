"""Statistics for benchmarks with nested levels: repeats inside processes inside sessions.

Repeats inside one process share its memory layout and thread placement, and processes inside one
session share a machine. Treating 10 processes x 5 repeats as 50 samples gives intervals that are
too narrow, and so does treating 4 machines x 5 processes as 20. The bootstrap here resamples the
outermost level first, then the levels inside it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Nested = Sequence[Any]  # numbers, or more of these
Floats = NDArray[np.float64]
MIN_UNITS = 5  # with fewer processes or sessions, their full range misses the truth too often


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def _numbers(values: Nested) -> bool:
    if len(values) == 0:
        raise ValueError("every level needs at least one measurement")
    return isinstance(values[0], int | float)


def centre(values: Nested) -> float:
    """Median of medians, from the innermost level outwards."""
    return float(np.median(values if _numbers(values) else [centre(v) for v in values]))


def _over(
    units: Nested, draw: Callable[..., Floats], size: int, rng: np.random.Generator
) -> Floats:
    """Medians over resampled units. draw(unit, n, rng) gives n independent values of one unit."""
    n = len(units)
    picks = rng.integers(n, size=(size, n))
    drawn = np.empty((size, n))
    for i, unit in enumerate(units):
        mask = picks == i
        drawn[mask] = draw(unit, int(mask.sum()), rng)
    out: Floats = np.median(drawn, axis=1)
    return out


def _centres(values: Nested, size: int, rng: np.random.Generator) -> Floats:
    if not _numbers(values):
        return _over(values, _centres, size, rng)
    resampled = rng.choice(np.asarray(values, dtype=float), size=(size, len(values)))
    out: Floats = np.median(resampled, axis=1)
    return out


def _ratios(pair: tuple[Nested, Nested], size: int, rng: np.random.Generator) -> Floats:
    return _centres(pair[0], size, rng) / _centres(pair[1], size, rng)


def _interval(samples: Floats, level: float) -> tuple[float, float]:
    tail = (1 - level) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return float(low), float(high)


def latency(values: Nested, level: float = 0.95, draws: int = 5000, seed: int = 0) -> Estimate:
    samples = _centres(values, draws, np.random.default_rng(seed))
    return Estimate(centre(values), *_interval(samples, level))


def speedup(
    baseline: Nested, candidate: Nested, level: float = 0.95, draws: int = 5000, seed: int = 0
) -> Estimate:
    """Baseline time / candidate time. Above 1 means the candidate is faster.

    The outermost level of both must be the same sessions in the same order. The ratio is taken
    inside each session, so a difference between machines or days cancels.
    """
    sessions = list(zip(baseline, candidate, strict=True))
    value = float(np.median([centre(b) / centre(c) for b, c in sessions]))
    samples = _over(sessions, _ratios, draws, np.random.default_rng(seed))
    return Estimate(value, *_interval(samples, level))


def mean_difference(
    baseline: Sequence[float],
    candidate: Sequence[float],
    level: float = 0.95,
    draws: int = 10_000,
    seed: int = 0,
) -> Estimate:
    """Mean of candidate - baseline over pairs, such as two versions' scores for each prompt."""
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("pairs are needed: both sides must have the same, non-zero length")
    change = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    picks = np.random.default_rng(seed).integers(len(change), size=(draws, len(change)))
    return Estimate(float(change.mean()), *_interval(change[picks].mean(axis=1), level))


def drift(processes: Sequence[Sequence[float]]) -> float:
    """Median over processes of last repeat / first repeat. Well above 1 suggests throttling."""
    return float(np.median([p[-1] / p[0] for p in processes]))
