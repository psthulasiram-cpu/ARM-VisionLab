import json
from pathlib import Path

import pytest

from armvisionlab import config, report, runner

CONFIGS = Path(__file__).parents[1] / "configs"


def load(name, **protocol):
    exp = config.load(CONFIGS / f"{name}.yaml")
    data = exp.to_dict()
    data["protocol"].update(protocol)
    return config.from_dict(data)


def test_schedule_is_blocked_random_and_repeatable():
    a, b = load("smoke-fp32", processes=8), load("smoke-bf16", processes=8)
    plan = runner.schedule([a, b], order_seed=1)
    assert plan == runner.schedule([a, b], order_seed=1)
    for block in range(8):
        assert {e.name for n, e in plan if n == block} == {a.name, b.name}
    assert len({e.name for n, e in plan[::2]}) == 2  # neither config always goes first


@pytest.mark.parametrize(
    ("source", "platform", "ci", "commit", "dirty", "expected"),
    [
        ("random-tiny", "arm-linux", False, "abc", False, "random-weights"),
        ("random-sd15", "arm-linux", False, "abc", False, "random-weights"),
        ("pretrained", "not-arm", False, "abc", False, "not-arm"),
        ("pretrained", "arm-linux", True, "abc", False, "ci-smoke"),
        ("pretrained", "arm-linux", False, "abc", True, "uncommitted-code"),
        ("pretrained", "arm-linux", False, None, None, "uncommitted-code"),
        ("pretrained", "apple-silicon", False, "abc", False, "measurement"),
    ],
)
def test_evidence_class(source, platform, ci, commit, dirty, expected):
    data = load("smoke-fp32").to_dict()
    data["workload"].update(source=source, model_id="org/model", revision="a" * 40)
    env = {"ci": ci, "git_commit": commit, "git_dirty": dirty}
    exp = config.from_dict(data)
    assert runner.evidence_class(exp, {"platform_class": platform}, env) == expected


@pytest.mark.slow
def test_end_to_end(tmp_path):
    exps = [load(n, processes=2, repeats=2) for n in ("smoke-fp32", "smoke-bf16")]
    path = runner.run(exps, tmp_path, log=lambda _: None)
    records = report.read([path])
    assert len(records) == 4
    for r in records:
        assert r["result"]["threads_effective"] == r["config"]["runtime"]["threads"]
        for run in r["result"]["runs"]:
            parts = sum(run["components_s"].values())
            assert 0.9 * run["total_s"] < parts <= run["total_s"]
            assert len(run["step_s"]) == r["config"]["workload"]["steps"]
    groups = report.group(records)
    assert len(groups) == 2
    for members in groups.values():
        summary = report.summarise(members)
        assert not any("images differ" in w for w in summary["warnings"])
        assert any("do not report" in w for w in summary["warnings"])


@pytest.mark.slow
def test_a_failed_worker_is_an_error(monkeypatch):
    exp = load("smoke-fp32")
    broken = json.loads(json.dumps(exp.to_dict()))
    broken["runtime"]["dtype"] = "nonsense"
    monkeypatch.setattr(config.Experiment, "to_dict", lambda self: broken)
    with pytest.raises(runner.WorkerError, match="nonsense"):
        runner.run_worker(exp)


@pytest.mark.slow
def test_profile_accounts_for_the_time():
    record = runner.run_profile(load("smoke-fp32", warmup=1, repeats=2))
    self_s = record["result"]["self_s"]
    assert record["evidence"] == "random-weights"
    assert {"text_encoder", "denoiser", "vae_decoder"} <= set(self_s)
    assert max(self_s["denoiser"], key=self_s["denoiser"].get) != "other"
    assert self_s["denoiser"]["convolution"] > 0
