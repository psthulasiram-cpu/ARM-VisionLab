"""Exploratory: inspect and time Arm's published Tiny-SD ExecuTorch files on this machine.

Each file runs in its own process, so its memory peak is its own.
"""

import collections
import json
import struct
import subprocess
import sys
import time
from pathlib import Path

REPO = "Arm/tiny-sd-int8-xnnpack-executorch-vivo-x300"
FILES = {
    "fp32": "tiny-sd_vivo-x300_executorch_original.pte",
    "int8": "tiny-sd_vivo-x300_executorch_optimized.pte",
}
SMALL = (
    "benchmarks/tiny-sd-vivo-x300-fp32.yaml",
    "benchmarks/tiny-sd-vivo-x300-int8.yaml",
    "config.yaml",
    "metadata.yaml",
    "pyproject.toml",
    "generation_results.json",
    "example.py",
)


def operators(path: Path) -> dict:
    """Instruction counts per method, from the program section only (weights are not read)."""
    from executorch.exir._serialize._flatbuffer import _program_flatbuffer_to_json

    with path.open("rb") as f:
        head = f.read(64)
        assert head[8:12] == b"eh00", head[:16]
        size = struct.unpack_from("<Q", head, 16)[0]
        f.seek(0)
        program = json.loads(_program_flatbuffer_to_json(f.read(size)))
    out = {}
    for plan in program["execution_plan"]:
        names = [o["name"] for o in plan["operators"]]
        count = collections.Counter()
        for chain in plan["chains"]:
            for step in chain["instructions"]:
                args = step["instr_args"]
                if "op_index" in args:
                    count[names[args["op_index"]]] += 1
                elif "delegate_index" in args:
                    count["DELEGATE " + plan["delegates"][args["delegate_index"]]["id"]] += 1
        out[plan["name"]] = dict(count.most_common())
    return out


def run(path: str, threads: int) -> None:
    import torch
    from executorch.extension.pybindings import portable_lib
    from executorch.runtime import Runtime

    from armvisionlab import memory

    portable_lib._unsafe_reset_threadpool(threads)
    program = Runtime.get().load_program(Path(path))
    gen = torch.Generator().manual_seed(0)
    inputs = {
        "text_encoder": [torch.randint(0, 49408, (1, 77), generator=gen)],
        "unet": [
            torch.randn(1, 4, 64, 64, generator=gen),
            torch.tensor([500]),
            torch.randn(2, 77, 768, generator=gen),
        ],
        "vae_decoder": [torch.randn(1, 4, 64, 64, generator=gen)],
    }
    out = {"threads": portable_lib._threadpool_get_thread_count(), "seconds": {}}
    for name in program.method_names:
        method = program.load_method(name)
        meta = method.metadata
        print("META", name, meta, flush=True)
        args = inputs[name]
        times = []
        for _ in range(1 + (3 if name == "unet" else 1)):
            t = time.perf_counter()
            try:
                result = method.execute(args)[0]
            except Exception as exc:  # report the declared inputs if ours do not fit
                print("INPUTS", name, repr(exc)[:300], flush=True)
                raise
            times.append(time.perf_counter() - t)
            print("TIME", name, round(times[-1], 2), flush=True)
        out["seconds"][name] = {"warmup": times[0], "runs": times[1:]}
        out["seconds"][name]["finite"] = bool(torch.isfinite(result).all())
        del method
    out["peak_rss_gb"] = memory.peak_rss_bytes() / 2**30
    print("RESULT", json.dumps(out), flush=True)


def main() -> None:
    from huggingface_hub import hf_hub_download, model_info

    sha = model_info(REPO).sha
    print("REVISION", sha)
    for name in SMALL:
        print(f"\n===== {name}")
        print(Path(hf_hub_download(REPO, name, revision=sha)).read_text())
    for label, name in FILES.items():
        path = Path(hf_hub_download(REPO, name, revision=sha))
        print(f"\nOPS {label} {json.dumps(operators(path))}", flush=True)
        done = subprocess.run([sys.executable, __file__, str(path), "2"], check=False)
        print("EXIT", label, done.returncode, flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run(sys.argv[1], int(sys.argv[2]))
    else:
        main()
