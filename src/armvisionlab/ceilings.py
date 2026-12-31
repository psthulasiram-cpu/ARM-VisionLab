"""Measure the most this CPU can do, using the C program in `native/ceilings.c`.

A kernel's speed means little alone. Next to the ceiling it shows how much of the hardware the
software uses, and how much faster a different instruction could make it.
"""

from __future__ import annotations

import platform
import random
import shutil
import statistics
import subprocess
import tempfile
from importlib import resources
from pathlib import Path
from typing import Any

# Test name -> the CPU feature it needs. The key says instruction and number format.
ARITHMETIC = {
    "fmla_fp32": "fp32",
    "fmla_fp16": "fp16",
    "bfmmla_bf16": "bf16",
    "sdot_int8": "dotprod",
    "smmla_int8": "i8mm",
}
MEMORY = ("read", "triad")


class CeilingError(RuntimeError):
    pass


def available(machine: str, features: list[str]) -> list[str]:
    """The arithmetic tests this CPU can run. Every 64-bit Arm CPU has FP32."""
    if machine.lower() not in ("arm64", "aarch64"):
        return []
    return [test for test, needs in ARITHMETIC.items() if needs in ("fp32", *features)]


def build(folder: Path, machine: str) -> Path:
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        raise CeilingError(
            "a C compiler is needed: run `xcode-select --install` on macOS, or install gcc"
        )
    flags = ["-O3", "-pthread"]
    if machine.lower() in ("arm64", "aarch64"):
        flags.append("-march=armv8.2-a+fp16+bf16+i8mm+dotprod")
    program = folder / "ceilings"
    source = resources.files("armvisionlab") / "native" / "ceilings.c"
    with resources.as_file(source) as path:
        done = subprocess.run(
            [compiler, *flags, str(path), "-o", str(program)],
            capture_output=True,
            text=True,
            check=False,
        )
    if done.returncode != 0:
        raise CeilingError(f"could not compile ceilings.c:\n{done.stderr[-2000:]}")
    return program


def parse(output: str) -> dict[str, float]:
    return {name: float(rate) for name, rate in (line.split() for line in output.splitlines())}


def measure(
    features: list[str], threads: int, seconds: float = 0.5, repeats: int = 5, seed: int = 0
) -> dict[str, Any]:
    """Billions of operations, or gigabytes, per second. Tests run in a new order each time."""
    machine = platform.machine()
    tests = [*available(machine, features), *MEMORY]
    rng = random.Random(seed)
    found: dict[str, list[float]] = {t: [] for t in tests}
    with tempfile.TemporaryDirectory() as folder:
        program = build(Path(folder), machine)
        for _ in range(repeats):
            order = rng.sample(tests, len(tests))
            done = subprocess.run(
                [str(program), str(threads), str(seconds), *order],
                capture_output=True,
                text=True,
                check=False,
            )
            if done.returncode != 0:
                raise CeilingError(f"ceilings failed: {done.stderr[-500:]}")
            for name, rate in parse(done.stdout).items():
                found[name].append(rate / 1e9)

    def summary(names: list[str]) -> dict[str, dict[str, Any]]:
        return {n: {"median": statistics.median(found[n]), "runs": found[n]} for n in names}

    return {
        "threads": threads,
        "giga_operations_per_s": summary([t for t in tests if t not in MEMORY]),
        "gigabytes_per_s": summary(list(MEMORY)),
    }
