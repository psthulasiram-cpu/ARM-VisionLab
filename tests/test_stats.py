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
    est = stats.speedup([[[2.0, 2.0]] * 5], [[[1.0, 1.0]] * 5])
    assert (est.value, est.low, est.high) == (2.0, 2.0, 2.0)


def test_speedup_is_taken_inside_each_session():
    """Machines that differ by a factor of three do not blur a speedup that all of them show."""
    machines = (1.0, 2.0, 3.0, 1.5, 2.5)
    baseline = [[[2.0 * m]] * 5 for m in machines]
    candidate = [[[1.0 * m]] * 5 for m in machines]
    est = stats.speedup(baseline, candidate)
    assert (est.value, est.low, est.high) == pytest.approx((2.0, 2.0, 2.0))
    with pytest.raises(ValueError, match="zip"):
        stats.speedup(baseline, candidate[:-1])


def test_one_session_gives_the_same_interval_as_its_processes_alone():
    processes = simulate(np.random.default_rng(3))
    assert stats.latency([processes]) == stats.latency(processes)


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


def test_pooling_sessions_would_be_overconfident():
    """Six machines x five processes are not thirty independent processes."""
    rng = np.random.default_rng(4)
    trials = 300
    hits = {"nested": 0, "pooled": 0}
    for i in range(trials):
        machines = simulate(rng, processes=6, between=0.02, within=0.01)
        sessions = [[[x] for x in machine] for machine in machines]
        pooled = [process for session in sessions for process in session]
        for name, data in (("nested", sessions), ("pooled", pooled)):
            est = stats.latency(data, draws=400, seed=i)
            hits[name] += est.low <= 1.0 <= est.high
    assert hits["nested"] / trials >= 0.88
    assert hits["pooled"] / trials < 0.80


def test_drift():
    assert stats.drift([[1.0, 1.0, 1.2]] * 3) == pytest.approx(1.2)


def test_mean_difference_is_paired():
    """Prompts differ far more than versions do, and pairing removes that difference."""
    prompts = np.random.default_rng(5).normal(20, 5, 200)
    est = stats.mean_difference(prompts.tolist(), (prompts - 0.1).tolist())
    assert (est.value, est.low, est.high) == pytest.approx((-0.1, -0.1, -0.1))
    with pytest.raises(ValueError, match="same, non-zero length"):
        stats.mean_difference([1.0, 2.0], [1.0])


def test_mean_difference_covers_the_truth_as_often_as_it_claims():
    rng = np.random.default_rng(6)
    trials = 400
    hits = 0
    for i in range(trials):
        change = rng.normal(0.3, 1.0, 100)
        est = stats.mean_difference([0.0] * 100, change.tolist(), draws=500, seed=i)
        hits += est.low <= 0.3 <= est.high
    assert 0.91 <= hits / trials <= 0.98
