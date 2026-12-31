import platform
import shutil

import pytest

from armvisionlab import ceilings, hardware


def test_only_supported_instructions_are_tried():
    assert ceilings.available("aarch64", []) == ["fmla_fp32"]
    assert ceilings.available("arm64", ["i8mm", "bf16"]) == [
        "fmla_fp32",
        "bfmmla_bf16",
        "smmla_int8",
    ]
    assert ceilings.available("x86_64", ["i8mm"]) == []


def test_parse():
    assert ceilings.parse("read 1.5e+10\ntriad 2e+10\n") == {"read": 1.5e10, "triad": 2e10}


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_measures_this_machine():
    features = hardware.collect()["features"]
    found = ceilings.measure(features, threads=1, seconds=0.05, repeats=2)
    assert all(v["median"] > 0.1 for v in found["gigabytes_per_s"].values())
    rates = {k: v["median"] for k, v in found["giga_operations_per_s"].items()}
    assert set(rates) == set(ceilings.available(platform.machine(), features))
    if "smmla_int8" in rates:
        # Eight times the arithmetic per instruction. Far less would mean a broken loop.
        assert rates["smmla_int8"] > 2 * rates["fmla_fp32"]
