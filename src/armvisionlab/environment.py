"""Record the software that produced a measurement."""

from __future__ import annotations

import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

PACKAGES = (
    "torch",
    "diffusers",
    "transformers",
    "numpy",
    "accelerate",
    "executorch",
    "torchao",
)
# Settings that change CPU kernels or threading. Nothing else is recorded, so a token held in
# another variable can never reach a results file.
_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OMP_PROC_BIND",
    "OMP_PLACES",
    "VECLIB_MAXIMUM_THREADS",
    "DNNL_DEFAULT_FPMATH_MODE",
    "LRU_CACHE_CAPACITY",
    "THP_MEM_ALLOC_ENABLE",
)


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def collect() -> dict[str, Any]:
    import torch

    status = _git("status", "--porcelain")
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "packages": {p: _version(p) for p in PACKAGES},
        "torch_build": torch.__config__.show(),
        "variables": {k: os.environ[k] for k in _ENV_VARS if k in os.environ},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "ci": os.environ.get("CI", "").lower() in ("true", "1"),
    }
