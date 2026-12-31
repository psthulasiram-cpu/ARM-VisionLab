import copy
import json

import pytest

from armvisionlab import cli, report


def record(seconds=(1.0, 1.0), **changes):
    base = {
        "schema_version": 1,
        "run_id": "s1",
        "evidence": "measurement",
        "config_hash": "c1",
        "config": {
            "name": "a",
            "seed": 0,
            "workload": {"batch_size": 1, "steps": 2},
            "runtime": {"threads": 1},
        },
        "hardware": {
            "id": "h1",
            "cpu": "x",
            "platform_class": "arm-linux",
            "power": {"governor": None},
        },
        "environment": {"git_commit": "abc", "packages": {"torch": "1"}},
        "result": {
            "runs": [
                {"total_s": s, "components_s": {"denoiser": s}, "image_sha256": "i"}
                for s in seconds
            ],
            "peak_rss_process_bytes": 10,
        },
    }
    out = copy.deepcopy(base)
    for path, value in changes.items():
        node = out
        *parents, last = path.split("__")
        for p in parents:
            node = node[p]
        node[last] = value
    return out


def test_a_clean_result_has_no_warnings():
    s = report.summarise([record()] * 5)
    assert s["warnings"] == []
    assert s["latency_s"] == 1.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"evidence": "ci-smoke"}, "do not report"),
        ({"seconds": (1.0, 1.3)}, "throttling"),
        ({"hardware__power": {"on_ac_power": False}}, "battery"),
        ({"hardware__power": {"low_power_mode": True}}, "Low Power"),
    ],
)
def test_warnings(changes, message):
    assert any(message in w for w in report.warnings([record(**changes)] * 5))


def test_few_processes_and_mismatched_images_are_flagged():
    odd = record()
    odd["result"]["runs"][0]["image_sha256"] = "other"
    found = " ".join(report.warnings([record(), odd]))
    assert "2 process" in found
    assert "images differ" in found


def test_machines_and_evidence_never_pool():
    records = [record(), record(hardware__id="h2"), record(evidence="ci-smoke")]
    assert len(report.group(records)) == 3


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"hardware__id": "h2"}, "different machines"),
        ({"evidence": "ci-smoke"}, "evidence classes differ"),
        ({"config__workload": {"batch_size": 1, "steps": 9}}, "different work"),
        ({"environment__packages": {"torch": "2"}}, "versions differ"),
    ],
)
def test_invalid_comparisons_are_refused(changes, message):
    with pytest.raises(report.ReportError, match=message):
        report.compare([record()] * 5, [record(**changes)] * 5)


def test_compare():
    out = report.compare([record((2.0, 2.0))] * 5, [record()] * 5)
    assert out["speedup"] == 2.0
    assert out["clear_difference"] is True


def test_a_step_is_the_denoiser_time_divided_by_the_steps():
    assert report.summarise([record((4.0, 4.0))] * 5)["denoiser_step_s"] == 2.0


def test_sessions_stay_apart_inside_a_group():
    """Pooled, the busy session would decide the median: eight processes against two."""
    records = [record((1.0, 1.0))] * 8 + [record((3.0, 3.0), run_id="s2")] * 2
    found = report.summarise(records)
    assert (found["sessions"], found["processes"], found["latency_s"]) == (2, 10, 2.0)
    assert any("only 2 sessions" in w for w in found["warnings"])


def test_compare_uses_only_sessions_that_measured_both():
    slow, fast = [record((2.0, 2.0))] * 5, [record()] * 5
    elsewhere = [record((9.0, 9.0), run_id="s2")] * 5
    out = report.compare(slow + elsewhere, fast)
    assert (out["speedup"], out["sessions"]) == (2.0, 1)
    assert any("left out 1 session" in w for w in out["warnings"])
    with pytest.raises(report.ReportError, match="same session"):
        report.compare(elsewhere, fast)


def test_command_line_picks_one_cpu(tmp_path, monkeypatch, capsys):
    path = tmp_path / "timings.jsonl"
    other = record((3.0, 3.0), run_id="s2", hardware__id="h2", hardware__cpu="y")
    path.write_text("".join(json.dumps(r) + "\n" for r in [record()] * 5 + [other] * 5))

    def avl(*words):
        monkeypatch.setattr("sys.argv", ["avl", *words])
        cli.main()
        return json.loads(capsys.readouterr().out)

    assert [g["cpu"] for g in avl("summarise", str(path))] == ["x", "y"]
    assert [g["latency_s"] for g in avl("summarise", str(path), "--cpu", "y")] == [3.0]
    names = ("--baseline", "a", "--candidate", "a")
    assert avl("compare", str(path), "--cpu", "x", *names)["speedup"] == 1.0
    with pytest.raises(SystemExit, match="choose one of these with --cpu: x, y"):
        avl("compare", str(path), *names)
    with pytest.raises(SystemExit, match="no runs from"):
        avl("summarise", str(path), "--cpu", "z")


def test_other_kinds_of_record_are_refused(tmp_path):
    path = tmp_path / "images.jsonl"
    path.write_text(json.dumps({"schema_version": 1, "kind": "image"}) + "\n")
    with pytest.raises(report.ReportError, match="'image' records"):
        report.read([path])
