import copy

import pytest

from armvisionlab import report


def record(seconds=(1.0, 1.0), **changes):
    base = {
        "schema_version": 1,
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
