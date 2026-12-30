"""Peak resident memory, measured the way each operating system allows.

On Linux, `getrusage().ru_maxrss` is unsafe for a benchmark worker: the value can carry over
from the process that launched it, so a large parent inflates a small child. VmHWM belongs to
the process's own address space, and it can also be reset after the model has loaded.
"""

from __future__ import annotations

import resource
import sys
from pathlib import Path


def parse_vm_hwm(status: str) -> int:
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    raise ValueError("VmHWM not found")


def peak_rss_bytes() -> int:
    if sys.platform == "linux":
        return parse_vm_hwm(Path("/proc/self/status").read_text())
    # macOS reports bytes here; Linux would report kibibytes.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def reset_peak() -> bool:
    """Restart peak tracking from now. Only Linux can; returns whether it worked."""
    if sys.platform != "linux":
        return False
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return False
    return True
