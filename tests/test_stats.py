import numpy as np
import pytest

from armvisionlab import stats


def simulate(rng, processes=10, repeats=5, mean=1.0, between=0.05, within=0.01):
    """Repeats that share a per-process offset, as real benchmark repeats do."""
    offsets = rng.normal(mean, between, size=(processes, 1))
    return (offsets + rng.normal(0, within, size=(processes, repeats))).tolist()


def test_centre_ignores_one_slow_run():
    assert stats.centre([[1.0, 1.0, 50.0], [1.0, 1.0, 1.0]]) == 1.0
    with pytest.raises(ValueError, match="at least one"):
        stats.centre([[1.0], []])


def test_uneven_groups_are_supported():
    est = stats.latency([[1.0, 1.1], [1.2], [0.9, 1.0, 1.1]])
    assert est.low <= est.value <= est.high


def test_speedup_direction():
    est = stats.speedup([[2.0, 2.0]] * 5, [[1.0, 1.0]] * 5)
    assert (est.value, est.low, est.high) == (2.0, 2.0, 2.0)


def test_interval_covers_the_truth_about_as_often_as_it_claims():
    rng = np.random.default_rng(1)
    trials = 300
    hits = 0
    for i in range(trials):
        est = stats.latency(simulate(rng), draws=400, seed=i)
        hits += est.low <= 1.0 <= est.high
    assert 0.90 <= hits / trials <= 1.0


def test_pooling_repeats_would_be_overconfident():
    """Why the bootstrap has two levels: the flat version misses the truth far too often."""
    rng = np.random.default_rng(2)
    trials = 300
    hits = 0
    for i in range(trials):
        flat = [[x] for group in simulate(rng) for x in group]
        est = stats.latency(flat, draws=400, seed=i)
        hits += est.low <= 1.0 <= est.high
    assert hits / trials < 0.85


def test_drift():
    assert stats.drift([[1.0, 1.0, 1.2]] * 3) == pytest.approx(1.2)
