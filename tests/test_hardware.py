"""Parsers are tested on hand-written excerpts, not on captures from real machines."""

import pytest

from armvisionlab import hardware

NEOVERSE_V2 = """\
processor       : 0
Features        : fp asimd asimdhp asimddp sve sve2 i8mm bf16
CPU implementer : 0x41
CPU part        : 0xd4f

processor       : 1
Features        : fp asimd asimdhp asimddp sve sve2 i8mm bf16
CPU implementer : 0x41
CPU part        : 0xd4f
"""
APPLE = """\
hw.perflevel0.name: Performance
hw.perflevel0.physicalcpu: 10
hw.perflevel0.l2cachesize: 16777216
hw.perflevel1.name: Efficiency
hw.perflevel1.physicalcpu: 4
hw.optional.arm.FEAT_DotProd: 1
hw.optional.arm.FEAT_I8MM: 1
hw.optional.arm.FEAT_BF16: 1
hw.optional.arm.FEAT_SME: 0
machdep.cpu.brand_string: Apple Example
"""


def test_linux_arm():
    info = hardware.parse_linux_cpuinfo(NEOVERSE_V2)
    assert info["cpu"] == "Neoverse V2"
    assert info["core_types"] == {"Neoverse V2": 2}
    assert set(info["features"]) == {"dotprod", "fp16", "sve", "sve2", "i8mm", "bf16"}


def test_unknown_core_is_reported_not_guessed():
    info = hardware.parse_linux_cpuinfo("CPU implementer : 0x41\nCPU part : 0xfff\n")
    assert info["cpu"] == "implementer 0x41 part 0xfff"


def test_macos():
    info = hardware.parse_macos_sysctl(APPLE)
    assert info["core_types"] == {"Performance": 10, "Efficiency": 4}
    assert info["features"] == ["bf16", "dotprod", "i8mm"]  # FEAT_SME: 0 is not support
    assert info["l2_bytes"] == {"Performance": 16777216}


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        ("Darwin", "arm64", "apple-silicon"),
        ("Linux", "aarch64", "arm-linux"),
        ("Windows", "ARM64", "arm-other"),
        ("Darwin", "x86_64", "not-arm"),
        ("Linux", "x86_64", "not-arm"),
    ],
)
def test_platform_class(system, machine, expected):
    assert hardware.platform_class(system, machine) == expected


def test_machine_id_is_stable():
    assert hardware.collect()["id"] == hardware.collect()["id"]
