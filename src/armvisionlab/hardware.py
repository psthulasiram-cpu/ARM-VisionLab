"""Identify the CPU, its instruction-set features and its power state.

Parsing is separate from collection so it can be tested on any machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

# Features that decide which matrix kernels a CPU backend can use.
FEATURES = ("dotprod", "fp16", "i8mm", "bf16", "sve", "sve2", "sme", "sme2")

_LINUX_FLAGS = {"asimddp": "dotprod", "asimdhp": "fp16"} | {
    f: f for f in ("i8mm", "bf16", "sve", "sve2", "sme", "sme2")
}
_MACOS_KEYS = {
    "FEAT_DotProd": "dotprod",
    "FEAT_FP16": "fp16",
    "FEAT_I8MM": "i8mm",
    "FEAT_BF16": "bf16",
    "FEAT_SME": "sme",
    "FEAT_SME2": "sme2",
}
# (implementer, part) from MIDR_EL1. Unknown parts are reported as raw numbers, never guessed.
_CORES = {
    (0x41, 0xD0B): "Cortex-A76",
    (0x41, 0xD0C): "Neoverse N1",
    (0x41, 0xD40): "Neoverse V1",
    (0x41, 0xD49): "Neoverse N2",
    (0x41, 0xD4F): "Neoverse V2",
    (0x41, 0xD84): "Neoverse V3",
    (0x41, 0xD8E): "Neoverse N3",
}


def _run(*cmd: str) -> str:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout if done.returncode == 0 else ""


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def parse_linux_cpuinfo(text: str) -> dict[str, Any]:
    cores: dict[str, int] = {}
    flags: set[str] = set()
    x86_name = None
    implementer = None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "CPU implementer":
            implementer = int(value, 16)
        elif key == "CPU part" and implementer is not None:
            part = int(value, 16)
            name = _CORES.get((implementer, part), f"implementer {implementer:#x} part {part:#x}")
            cores[name] = cores.get(name, 0) + 1
        elif key == "Features":
            flags |= set(value.split())
        elif key == "model name":
            x86_name = value
    return {
        "cpu": " + ".join(sorted(cores)) or x86_name or "unknown",
        "core_types": cores,
        "features": sorted({name for flag, name in _LINUX_FLAGS.items() if flag in flags}),
    }


def parse_macos_sysctl(text: str) -> dict[str, Any]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(": ")
        if sep:
            values[key.strip()] = value.strip()
    core_types = {
        values.get(f"hw.perflevel{i}.name", f"perflevel{i}"): int(count)
        for i in range(4)
        if (count := values.get(f"hw.perflevel{i}.physicalcpu"))
    }
    features = {
        name for key, name in _MACOS_KEYS.items() if values.get(f"hw.optional.arm.{key}") == "1"
    }
    return {
        "cpu": values.get("machdep.cpu.brand_string", "unknown"),
        "core_types": core_types,
        "features": sorted(features),
        "l2_bytes": {
            level: int(size)
            for i, level in enumerate(core_types)
            if (size := values.get(f"hw.perflevel{i}.l2cachesize"))
        },
    }


def platform_class(system: str, machine: str) -> str:
    """The label that keeps Apple Silicon results apart from every other Arm result."""
    if machine.lower() not in ("arm64", "aarch64"):
        return "not-arm"
    if system == "Darwin":
        return "apple-silicon"
    return "arm-linux" if system == "Linux" else "arm-other"


def _power_state(system: str) -> dict[str, Any]:
    if system == "Darwin":
        settings = _run("pmset", "-g")
        low = [ln.split()[-1] for ln in settings.splitlines() if "lowpowermode" in ln]
        return {
            "on_ac_power": "AC Power" in _run("pmset", "-g", "batt"),
            "low_power_mode": low[0] == "1" if low else None,
        }
    governor = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return {"governor": governor}


def collect() -> dict[str, Any]:
    """Describe this machine. `id` is stable across runs; `power` and `load_1m` are not."""
    import psutil

    system, machine = platform.system(), platform.machine()
    if system == "Darwin":
        info = parse_macos_sysctl(_run("sysctl", "hw", "machdep.cpu"))
        virtual = _run("sysctl", "-n", "kern.hv_vmm_present").strip() == "1"
        virtualisation = "vm" if virtual else "none"
    else:
        info = parse_linux_cpuinfo(_read("/proc/cpuinfo") or "")
        # The command exits non-zero when it answers "none", so its status is ignored.
        try:
            virtualisation = subprocess.run(
                ["systemd-detect-virt"], capture_output=True, text=True, timeout=10, check=False
            ).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            virtualisation = ""
    identity: dict[str, Any] = {
        "platform_class": platform_class(system, machine),
        "machine": machine,
        **info,
        "logical_cpus": os.cpu_count(),
        "memory_bytes": psutil.virtual_memory().total,
        "virtualisation": virtualisation or "unknown",
    }
    # Total memory can shift slightly between boots, so the id rounds it to whole GiB.
    stable = {**identity, "memory_bytes": round(identity["memory_bytes"] / 2**30)}
    digest = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:12]
    return {
        "id": digest,
        **identity,
        "power": _power_state(system),
        "load_1m": os.getloadavg()[0],
    }
