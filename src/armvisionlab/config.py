"""Strict experiment configuration.

A misspelt key silently ignored is a wrong experiment, so unknown keys, wrong types and
unpinned models are all errors.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

SOURCES = ("random-mini", "random-sd15", "random-tiny-sd", "pretrained")
SCHEDULERS = ("ddim", "euler", "dpmpp-2m")
# Precisions each backend supports. With "executorch" only the denoiser is compiled, and "int8"
# means dynamic INT8 for its convolutions and linear layers. Everything else stays in FP32 unless
# `attention_dtype` or `pytorch_dtype` says otherwise.
BACKENDS = {"pytorch-eager": ("float32", "bfloat16"), "executorch": ("float32", "int8")}
_COMMIT = re.compile(r"[0-9a-f]{40}")


class ConfigError(ValueError):
    """The configuration does not describe a valid, reproducible experiment."""


@dataclass(frozen=True)
class Workload:
    source: str
    height: int
    width: int
    steps: int
    guidance_scale: float
    scheduler: str = "ddim"
    batch_size: int = 1
    prompt: str = "a photograph of a red bicycle leaning against a brick wall"
    model_id: str | None = None
    revision: str | None = None


@dataclass(frozen=True)
class Runtime:
    threads: int
    dtype: str = "float32"
    backend: str = "pytorch-eager"
    # ExecuTorch only. True exports attention as PyTorch defines it, with a check for fully
    # masked rows. False uses an ordinary softmax, which gives the same result without a mask.
    softmax_guard: bool | None = None
    # ExecuTorch only, and None means FP32. "float16" runs attention alone in FP16.
    attention_dtype: str | None = None
    # ExecuTorch only, and None means FP32. Precision of the text encoder and VAE decoder, which
    # stay in PyTorch.
    pytorch_dtype: str | None = None


@dataclass(frozen=True)
class Protocol:
    processes: int
    warmup: int
    repeats: int
    cooldown_s: float = 0.0


@dataclass(frozen=True)
class Experiment:
    name: str
    seed: int
    workload: Workload
    runtime: Runtime
    protocol: Protocol

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def config_hash(self) -> str:
        """Identity of the measured condition.

        The name and the protocol are left out: renaming a run, or repeating it more often,
        does not change what is being measured. Options that do not apply are None and are left
        out too, so adding an option later does not rename the conditions already measured.
        """
        data = self.to_dict()
        condition: dict[str, Any] = {"seed": self.seed}
        for section in ("workload", "runtime"):
            condition[section] = {k: v for k, v in data[section].items() if v is not None}
        text = json.dumps(condition, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def with_threads(self, threads: int) -> Experiment:
        """The same experiment at another thread count, named so results stay distinguishable."""
        if threads < 1:
            raise ConfigError("threads must be >= 1")
        runtime = replace(self.runtime, threads=threads)
        return replace(self, name=f"{self.name}-t{threads}", runtime=runtime)


_TYPES: dict[str, tuple[type, ...]] = {
    "str": (str,),
    "int": (int,),
    "float": (int, float),
    "str | None": (str, type(None)),
    "bool | None": (bool, type(None)),
}


def _build(cls: Any, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping")
    known = {f.name: f for f in fields(cls)}
    if unknown := sorted(set(data) - set(known)):
        raise ConfigError(f"{where}: unknown key(s) {', '.join(map(str, unknown))}")
    for key, value in data.items():
        allowed = _TYPES.get(str(known[key].type))
        # bool is a subclass of int, so `threads: true` needs its own check.
        wrong_bool = isinstance(value, bool) and bool not in (allowed or (bool,))
        if allowed and (wrong_bool or not isinstance(value, allowed)):
            raise ConfigError(f"{where}.{key}: expected {known[key].type}, got {value!r}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _one_of(value: str, allowed: tuple[str, ...], where: str) -> None:
    _require(value in allowed, f"{where}: {value!r} is not one of {', '.join(allowed)}")


def from_dict(data: Any) -> Experiment:
    if not isinstance(data, dict):
        raise ConfigError("experiment: expected a mapping")
    parts = dict(data)
    for key, cls in (("workload", Workload), ("runtime", Runtime), ("protocol", Protocol)):
        if key not in parts:
            raise ConfigError(f"experiment: missing section {key!r}")
        parts[key] = _build(cls, parts[key], key)
    exp: Experiment = _build(Experiment, parts, "experiment")

    w, r, p = exp.workload, exp.runtime, exp.protocol
    _one_of(w.source, SOURCES, "workload.source")
    _one_of(w.scheduler, SCHEDULERS, "workload.scheduler")
    _one_of(r.backend, tuple(BACKENDS), "runtime.backend")
    _one_of(r.dtype, BACKENDS[r.backend], f"runtime.dtype with {r.backend}")
    compiled = r.backend == "executorch"
    _require(
        (r.softmax_guard is not None) == compiled,
        "runtime.softmax_guard: set true or false with executorch, and leave it out otherwise",
    )
    _require(
        r.attention_dtype is None or (r.attention_dtype == "float16" and r.softmax_guard is False),
        "runtime.attention_dtype: only float16, and only with softmax_guard: false",
    )
    _require(
        r.pytorch_dtype is None or (r.pytorch_dtype == "bfloat16" and compiled),
        "runtime.pytorch_dtype: only bfloat16, and only with executorch",
    )
    _require(w.height % 8 == 0 and w.width % 8 == 0, "workload: height and width must divide by 8")
    _require(min(w.height, w.width) >= 64, "workload: height and width must be at least 64")
    _require(w.steps >= 1 and w.batch_size >= 1, "workload: steps and batch_size must be >= 1")
    _require(r.threads >= 1, "runtime.threads: must be >= 1")
    _require(p.processes >= 1 and p.repeats >= 1, "protocol: processes and repeats must be >= 1")
    _require(p.warmup >= 0 and p.cooldown_s >= 0, "protocol: warmup and cooldown_s must be >= 0")
    if w.source == "pretrained":
        _require(bool(w.model_id), "workload.model_id: required for pretrained models")
        _require(
            bool(_COMMIT.fullmatch(w.revision or "")),
            "workload.revision: pin a 40-character commit, because a branch such as 'main' can "
            f"change under you. Find it with: avl resolve-revision {w.model_id}",
        )
    return exp


def override(exp: Experiment, settings: list[str]) -> Experiment:
    """Change single values, written as `section.key=value`. The result is checked in full."""
    data = exp.to_dict()
    for setting in settings:
        name, sep, value = setting.partition("=")
        section, dot, key = name.partition(".")
        if not (sep and dot) or key not in data.get(section, {}):
            raise ConfigError(f"--set {setting}: write it as section.key=value")
        data[section][key] = yaml.safe_load(value)
    return from_dict(data)


def load(path: str | Path) -> Experiment:
    try:
        return from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except (ConfigError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
