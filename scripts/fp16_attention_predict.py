"""Predict the FP16 attention experiment, before running it. See docs/fp16-attention.md.

The starting point is the profile of the INT8 denoiser without a softmax guard. No FP16 kernel has
been timed on this CPU. Its matrix products and softmax are assumed to reach the same share of the
FP16 peak as they reached of the FP32 peak, so they speed up by the ratio of the two peaks.

Usage: fp16_attention_predict.py results/exploratory/int8-puzzle
"""

import json
import sys
from pathlib import Path
from statistics import mean, median

from int8_puzzle_predict import CONFIG, GUIDED_CALLS, work

from armvisionlab import config, counting

SIZES = (256, 384, 512, 768)
THREADS = 2
ATTENTION = ("Batch Matrix Multiply", "Softmax")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def operators(profiles: list[dict], name: str) -> dict[str, float]:
    """Mean seconds per operator over the profiles of one version at 512x512."""
    chosen = [
        r["result"]["operators"]
        for r in profiles
        if r["config"]["name"] == name
        and r["config"]["runtime"]["threads"] == THREADS
        and r["config"]["workload"]["height"] == 512
    ]
    return {op: mean(r[op]["self_s"] for r in chosen) for op in chosen[0]}


def main() -> None:
    folder = Path(sys.argv[1])
    profiles = read(folder / "profiles.jsonl")
    ceilings = json.loads((folder / "ceilings.json").read_text())["ceilings"]
    peak = next(c for c in ceilings if c["threads"] == THREADS)["giga_operations_per_s"]
    faster = peak["fmla_fp16"]["median"] / peak["fmla_fp32"]["median"]

    before = operators(profiles, "executorch-int8-plain")
    with_guard = operators(profiles, "executorch-int8-guard")
    # Scaling the queries and not the scores, as the version with a guard already does.
    multiply = "Multiply (ND) #1"
    parts = {
        "layers": sum(
            s
            for op, s in before.items()
            if op.startswith(("Conv", "Fully")) and "Convert" not in op
        ),
        "attention": sum(s for op, s in before.items() if op.startswith(ATTENTION)),
    }
    parts["rest"] = (
        sum(before.values()) - sum(parts.values()) - before[multiply] + with_guard[multiply]
    )

    amount = {}
    for size in SIZES:
        settings = [f"workload.height={size}", f"workload.width={size}"]
        exp = config.override(config.load(CONFIG), ["workload.source=random-tiny-sd", *settings])
        amount[size] = work(counting.count(exp)["components"]["denoiser"])
    call_s: dict[str, dict[int, float]] = {"fp32_attention": {}, "fp16_attention": {}}
    for size in SIZES:
        scaled = {g: s * amount[size][g] / amount[512][g] for g, s in parts.items()}
        call_s["fp32_attention"][size] = sum(scaled.values())
        call_s["fp16_attention"][size] = (
            scaled["layers"] + scaled["rest"] + scaled["attention"] / faster
        )

    images = {r["image"].removeprefix("image-"): r["result"] for r in read(folder / "images.jsonl")}
    others = {  # text encoder and decoder, as timed with 25 guided steps
        "fp32": median(
            r["total_s"] - r["components_s"]["denoiser"]
            for name, r in images.items()
            if name != "pytorch-bf16"
        ),
        "bf16": images["pytorch-bf16"]["total_s"]
        - images["pytorch-bf16"]["components_s"]["denoiser"],
    }

    def image(attention: str, rest: str, calls: int) -> float:
        return calls * call_s[f"{attention}_attention"][512] + others[rest]

    mixes = {
        "executorch-int8-plain": ("fp32", "fp32"),
        "executorch-int8-fp16-attention": ("fp16", "fp32"),
        "executorch-int8-fp16-attention-bf16-rest": ("fp16", "bf16"),
    }
    result = {
        "fp16_peak_over_fp32_peak": faster,
        "parts_at_512_s": parts,
        "call_s": call_s,
        "speedup_of_a_call": {
            size: call_s["fp32_attention"][size] / call_s["fp16_attention"][size] for size in SIZES
        },
        "image_s_25_guided_steps": {n: image(a, r, GUIDED_CALLS) for n, (a, r) in mixes.items()},
        "image_s_4_steps": {n: image(a, r, 4) for n, (a, r) in mixes.items()},
        "work_per_call": amount,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
