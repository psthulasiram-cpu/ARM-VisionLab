import subprocess
import sys

import pytest

from armvisionlab import memory

MIB = 2**20


def test_parse():
    assert memory.parse_vm_hwm("VmPeak:\t 9 kB\nVmHWM:\t 2048 kB\n") == 2 * MIB
    with pytest.raises(ValueError, match="VmHWM"):
        memory.parse_vm_hwm("nothing")


def test_child_does_not_inherit_the_parents_peak():
    ballast = bytearray(400 * MIB)
    code = "from armvisionlab.memory import peak_rss_bytes; print(peak_rss_bytes())"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert len(ballast) == 400 * MIB
    assert int(done.stdout) < 200 * MIB


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux can reset the peak")
def test_reset_forgets_an_earlier_peak():
    ballast = bytearray(300 * MIB)
    high = memory.peak_rss_bytes()
    del ballast
    if not memory.reset_peak():
        pytest.skip("this kernel does not allow the reset")
    assert memory.peak_rss_bytes() < high - 200 * MIB
