"""Turn raw records into summaries, refusing comparisons the data cannot support."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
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
            records.append(record)
    if not records:
        raise ReportError("no records found")
    return records


def group(records: Iterable[Record]) -> dict[tuple[str, str, str], list[Record]]:
    """One group = same condition, same machine, same evidence class. Machines never pool."""
    groups: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
    for r in records:
        groups[(r["config_hash"], r["hardware"]["id"], r["evidence"])].append(r)
    return dict(groups)


def totals(records: Iterable[Record]) -> list[list[float]]:
    return [[run["total_s"] for run in r["result"]["runs"]] for r in records]


def warnings(records: list[Record]) -> list[str]:
    found = []
    if (kind := records[0]["evidence"]) != "measurement":
        found.append(f"evidence class is '{kind}': do not report these numbers as results")
    if len(records) < stats.MIN_PROCESSES:
        found.append(f"only {len(records)} process(es): the interval is not trustworthy")
    if (d := stats.drift(totals(records))) > DRIFT_LIMIT:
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
    est = stats.latency(totals(records))
    names = runs[0]["components_s"]
    components = {n: stats.centre(_component(records, n)) for n in names}
    return {
        "name": first["config"]["name"],
        "config_hash": first["config_hash"],
        "cpu": first["hardware"]["cpu"],
        "platform_class": first["hardware"]["platform_class"],
        "evidence": first["evidence"],
        "processes": len(records),
        "runs": len(runs),
        "latency_s": est.value,
        "ci95_s": [est.low, est.high],
        "images_per_s": first["config"]["workload"]["batch_size"] / est.value,
        "components_s": components,
        "peak_rss_process_bytes": max(r["result"]["peak_rss_process_bytes"] for r in records),
        "warnings": warnings(records),
    }


def _component(records: list[Record], name: str) -> list[list[float]]:
    return [[run["components_s"][name] for run in r["result"]["runs"]] for r in records]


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
    est = stats.speedup(totals(baseline), totals(candidate))
    components = {}
    for name in a["result"]["runs"][0]["components_s"]:
        part = stats.speedup(_component(baseline, name), _component(candidate, name))
        components[name] = {"speedup": part.value, "ci95": [part.low, part.high]}
    return {
        "baseline": a["config"]["name"],
        "candidate": b["config"]["name"],
        "speedup": est.value,
        "ci95": [est.low, est.high],
        "clear_difference": not est.low <= 1.0 <= est.high,
        "components": components,
        "warnings": sorted({*warnings(baseline), *warnings(candidate)}),
    }
