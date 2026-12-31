"""Turn raw records into summaries, refusing comparisons the data cannot support."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION, stats

Record = dict[str, Any]
DRIFT_LIMIT = 1.05


class ReportError(ValueError):
    pass


def read(paths: Iterable[Path]) -> list[Record]:
    records = []
    for path in paths:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            record = json.loads(line)
            if record.get("schema_version") != SCHEMA_VERSION:
                raise ReportError(f"{path}:{number}: unsupported schema version")
            if "kind" in record:
                raise ReportError(f"{path}:{number}: holds '{record['kind']}' records, not timings")
            records.append(record)
    if not records:
        raise ReportError("no records found")
    return records


def group(records: Iterable[Record]) -> dict[tuple[str, str, str], list[Record]]:
    """One group = same condition, same type of machine, same evidence class.

    `hardware.id` cannot tell equal cloud machines apart, so sessions stay separate inside a group.
    """
    groups: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
    for r in records:
        groups[(r["config_hash"], r["hardware"]["id"], r["evidence"])].append(r)
    return dict(groups)


def nested(records: Iterable[Record], value: Callable[[Any], float]) -> list[list[list[float]]]:
    """value(run) for every run, as sessions of processes of repeats."""
    sessions: dict[str, list[list[float]]] = defaultdict(list)
    for r in records:
        sessions[r["run_id"]].append([value(run) for run in r["result"]["runs"]])
    return [sessions[run_id] for run_id in sorted(sessions)]


def _total(run: Any) -> float:
    return float(run["total_s"])


def _component(name: str, calls: int = 1) -> Callable[[Any], float]:
    return lambda run: float(run["components_s"][name]) / calls


def warnings(records: list[Record]) -> list[str]:
    found = []
    sessions = nested(records, _total)
    if (kind := records[0]["evidence"]) != "measurement":
        found.append(f"evidence class is '{kind}': do not report these numbers as results")
    if len(records) < stats.MIN_UNITS:
        found.append(f"only {len(records)} process(es): the interval is not trustworthy")
    if 1 < len(sessions) < stats.MIN_UNITS:
        found.append(f"only {len(sessions)} sessions: the interval may be too narrow")
    if (d := stats.drift([process for s in sessions for process in s])) > DRIFT_LIMIT:
        found.append(f"latency rose {100 * (d - 1):.0f}% within processes: check for throttling")
    if len({run["image_sha256"] for r in records for run in r["result"]["runs"]}) > 1:
        found.append("images differ between runs that should be identical")
    if len({r["environment"]["git_commit"] for r in records}) > 1:
        found.append("records come from different commits")
    if any(r["hardware"]["power"].get("on_ac_power") is False for r in records):
        found.append("some runs were on battery")
    if any(r["hardware"]["power"].get("low_power_mode") for r in records):
        found.append("some runs were in Low Power Mode")
    return found


def summarise(records: list[Record]) -> dict[str, Any]:
    first = records[0]
    runs = [run for r in records for run in r["result"]["runs"]]
    est = stats.latency(nested(records, _total))
    names = runs[0]["components_s"]
    components = {n: stats.centre(nested(records, _component(n))) for n in names}
    steps = first["config"]["workload"]["steps"]
    step = stats.latency(nested(records, _component("denoiser", steps)))
    return {
        "name": first["config"]["name"],
        "config_hash": first["config_hash"],
        "cpu": first["hardware"]["cpu"],
        "platform_class": first["hardware"]["platform_class"],
        "evidence": first["evidence"],
        "sessions": len({r["run_id"] for r in records}),
        "processes": len(records),
        "runs": len(runs),
        "latency_s": est.value,
        "ci95_s": [est.low, est.high],
        "images_per_s": first["config"]["workload"]["batch_size"] / est.value,
        "components_s": components,
        "denoiser_step_s": step.value,
        "denoiser_step_ci95_s": [step.low, step.high],
        "peak_rss_process_bytes": max(r["result"]["peak_rss_process_bytes"] for r in records),
        "warnings": warnings(records),
    }


def compare(baseline: list[Record], candidate: list[Record]) -> dict[str, Any]:
    a, b = baseline[0], candidate[0]
    if a["hardware"]["id"] != b["hardware"]["id"]:
        raise ReportError(
            "these runs come from different machines; a speedup across machines measures the "
            "hardware, not the optimisation"
        )
    if a["evidence"] != b["evidence"]:
        raise ReportError(f"evidence classes differ: {a['evidence']} and {b['evidence']}")
    for key in ("seed", "workload"):
        if a["config"][key] != b["config"][key]:
            raise ReportError(f"'{key}' differs, so the two runs do different work")
    if a["environment"]["packages"] != b["environment"]["packages"]:
        raise ReportError("package versions differ between the two runs")
    everything = [*baseline, *candidate]
    shared = {r["run_id"] for r in baseline} & {r["run_id"] for r in candidate}
    if not shared:
        raise ReportError(
            "never measured in the same session, so a difference may come from the machine or the "
            "day; give both configs to one 'avl run'"
        )
    baseline, candidate = ([r for r in s if r["run_id"] in shared] for s in (baseline, candidate))
    est = stats.speedup(nested(baseline, _total), nested(candidate, _total))
    components = {}
    for name in a["result"]["runs"][0]["components_s"]:
        value = _component(name)
        part = stats.speedup(nested(baseline, value), nested(candidate, value))
        components[name] = {"speedup": part.value, "ci95": [part.low, part.high]}
    found = {*warnings(baseline), *warnings(candidate)}
    if left_out := len({r["run_id"] for r in everything} - shared):
        found.add(f"left out {left_out} session(s) that measured only one of the two")
    return {
        "baseline": a["config"]["name"],
        "candidate": b["config"]["name"],
        "sessions": len(shared),
        "speedup": est.value,
        "ci95": [est.low, est.high],
        "clear_difference": not est.low <= 1.0 <= est.high,
        "components": components,
        "warnings": sorted(found),
    }
