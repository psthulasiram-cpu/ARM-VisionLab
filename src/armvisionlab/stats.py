"""Statistics for benchmarks with two levels: repeats inside processes.

Repeats inside one process share its memory layout and thread placement, so they are not
independent. Treating 10 processes x 5 repeats as 50 samples gives intervals that are too
narrow. The bootstrap here resamples processes first, then repeats within them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Groups = Sequence[Sequence[float]]
Floats = NDArray[np.float64]
MIN_PROCESSES = 5


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def centre(groups: Groups) -> float:
    """Median over processes of each process's median."""
    if not groups or any(len(g) == 0 for g in groups):
        raise ValueError("every process needs at least one measurement")
    return float(np.median([np.median(g) for g in groups]))


def _bootstrap(groups: Groups, draws: int, rng: np.random.Generator) -> Floats:
    n = len(groups)
    picks = rng.integers(n, size=(draws, n))
    medians = np.empty((draws, n))
    for i, group in enumerate(groups):
        values = np.asarray(group, dtype=float)
        mask = picks == i
        resampled = rng.choice(values, size=(int(mask.sum()), len(values)))
        medians[mask] = np.median(resampled, axis=1)
    out: Floats = np.median(medians, axis=1)
    return out


def _interval(samples: Floats, level: float) -> tuple[float, float]:
    tail = (1 - level) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return float(low), float(high)


def latency(groups: Groups, level: float = 0.95, draws: int = 5000, seed: int = 0) -> Estimate:
    value = centre(groups)
    low, high = _interval(_bootstrap(groups, draws, np.random.default_rng(seed)), level)
    return Estimate(value, low, high)


def speedup(
    baseline: Groups, candidate: Groups, level: float = 0.95, draws: int = 5000, seed: int = 0
) -> Estimate:
    """Baseline time / candidate time. Above 1 means the candidate is faster."""
    value = centre(baseline) / centre(candidate)
    rng = np.random.default_rng(seed)
    ratios = _bootstrap(baseline, draws, rng) / _bootstrap(candidate, draws, rng)
    low, high = _interval(ratios, level)
    return Estimate(value, low, high)


def drift(groups: Groups) -> float:
    """Median over processes of last repeat / first repeat. Well above 1 suggests throttling."""
    return float(np.median([g[-1] / g[0] for g in groups]))
