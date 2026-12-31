"""Run experiments in fresh processes, interleaved in random order, and store every raw timing."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION, environment, hardware
from .config import ConfigError, Experiment


class WorkerError(RuntimeError):
    """A replicate failed. Its error is reported, never skipped."""


def evidence_class(
    exp: Experiment, hw: dict[str, Any], env: dict[str, Any], timed: bool = True
) -> str:
    """What a result may be used to claim. Anything not 'measurement' stays out of the report.

    Load on a shared test machine disturbs timings. It cannot change what an image looks like.
    """
    if exp.workload.source != "pretrained":
        return "random-weights"
    if hw["platform_class"] == "not-arm":
        return "not-arm"
    if env["ci"] and timed:
        return "ci-smoke"
    if env["git_commit"] is None or env["git_dirty"]:
        return "uncommitted-code"
    return "measurement"


def schedule(experiments: Sequence[Experiment], order_seed: int) -> list[tuple[int, Experiment]]:
    """Randomised blocks: each block runs every configuration once, in a new order.

    Slow drift (temperature, background load) then spreads over all configurations instead of
    falling on whichever one ran last.
    """
    rng = random.Random(order_seed)
    plan: list[tuple[int, Experiment]] = []
    for block in range(max(e.protocol.processes for e in experiments)):
        due = [e for e in experiments if block < e.protocol.processes]
        rng.shuffle(due)
        plan += [(block, e) for e in due]
    return plan


def _start(job: str, exp: Experiment, **options: Any) -> dict[str, Any]:
    env = {**os.environ, "OMP_NUM_THREADS": str(exp.runtime.threads)}
    done = subprocess.run(
        [sys.executable, "-m", "armvisionlab.worker"],
        input=json.dumps({"job": job, "config": exp.to_dict(), "options": options}),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if done.returncode != 0:
        raise WorkerError(f"{exp.name}: worker exited {done.returncode}\n{done.stderr[-3000:]}")
    result: dict[str, Any] = json.loads(done.stdout)
    return result


def prepare(exp: Experiment) -> dict[str, Any] | None:
    """Compile what must be compiled, before and apart from anything that is timed."""
    if exp.runtime.backend != "executorch":
        return None
    from . import executorch_backend

    executorch_backend.require()
    return _start("compile", exp)


def run_worker(exp: Experiment) -> dict[str, Any]:
    result = _start("measure", exp)
    if not all(run["finite"] for run in result["runs"]):
        raise WorkerError(f"{exp.name}: the image contains NaN or infinity; timing discarded")
    return result


def _session_record(kind: str, exp: Experiment, timed: bool = True) -> dict[str, Any]:
    env, hw = environment.collect(), hardware.collect()
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "evidence": evidence_class(exp, hw, env, timed),
        "config_hash": exp.config_hash,
        "config": exp.to_dict(),
        "hardware": hw,
        "environment": env,
        "compiled": prepare(exp),
    }


def run_profile(exp: Experiment) -> dict[str, Any]:
    return {**_session_record("profile", exp), "result": _start("profile", exp)}


def run_generate(exp: Experiment, image: Path, nudge: float = 0.0) -> dict[str, Any]:
    """Make one image and save it, with a record of how it was made beside it."""
    record = _session_record("image", exp)
    record["result"] = _start("generate", exp, image=str(image), nudge=nudge)
    image.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def run_gallery(
    exp: Experiment, prompts: Sequence[tuple[int, str]], folder: Path, nudge: float = 0.0
) -> dict[str, Any]:
    """One image per prompt, saved in a folder with a record of how they were made."""
    if exp.workload.batch_size != 1:
        raise ConfigError(f"{exp.name}: a gallery needs batch_size 1")
    folder.mkdir(parents=True)  # an existing folder may hold another version's images
    record = _session_record("gallery", exp, timed=False)
    options = {"prompts": list(prompts), "folder": str(folder), "nudge": nudge}
    record["result"] = _start("gallery", exp, **options)
    (folder / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def run_error(
    reference: Experiment, candidates: Sequence[Experiment], every: int
) -> dict[str, Any]:
    """Single-call error of each candidate's denoiser on the reference's own inputs."""
    for exp in candidates:
        if exp.workload != reference.workload or exp.seed != reference.seed:
            raise ConfigError(f"{exp.name}: must do the same work as {reference.name}")
    compiled = {exp.name: prepare(exp) for exp in candidates}
    options = {"candidates": [exp.to_dict() for exp in candidates], "every": every}
    return {
        **_session_record("denoiser-error", reference),
        "compiled": compiled,
        "result": _start("error", reference, **options),
    }


def run(
    experiments: Sequence[Experiment],
    out_dir: Path,
    order_seed: int = 0,
    log: Callable[[str], None] = print,
) -> Path:
    env = environment.collect()
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:6]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_id}.jsonl"
    plan = schedule(experiments, order_seed)
    compiled = {e.name: prepare(e) for e in experiments}
    with path.open("x", encoding="utf-8") as sink:
        for position, (block, exp) in enumerate(plan):
            hw = hardware.collect()  # each time: load and power state change during a session
            result = run_worker(exp)
            record = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "evidence": evidence_class(exp, hw, env),
                "order": {"seed": order_seed, "block": block, "position": position},
                "config_hash": exp.config_hash,
                "config": exp.to_dict(),
                "hardware": hw,
                "environment": env,
                "compiled": compiled[exp.name],
                "result": result,
            }
            sink.write(json.dumps(record) + "\n")
            sink.flush()  # an interrupted session keeps the replicates it finished
            log(f"[{position + 1}/{len(plan)}] {exp.name} block {block}")
            if exp.protocol.cooldown_s and position + 1 < len(plan):
                time.sleep(exp.protocol.cooldown_s)
    return path
