"""Predict the outcome of the INT8 experiment, before running it. See docs/int8-puzzle.md.

The only assumption: each group of operators keeps the speed it had in one earlier profile at
512x512. What changes with the image size, or when the guard goes, is how much work there is.

Usage: int8_puzzle_predict.py PUBLISHED_FILES.json SD15_PROFILE.json SD15_COUNTS.json
"""

import json
import sys
from pathlib import Path

from armvisionlab import config, counting
from armvisionlab.executorch_backend import summarise_events

SIZES = (256, 384, 512)
GUIDED_CALLS = 2 * 25  # Arm's published settings: 25 steps, each with and without the prompt
CONFIG = Path("configs/int8-puzzle/pytorch-fp32.yaml")


def grouped(seconds: dict[str, float]) -> dict[str, float]:
    """Four groups. XNNPACK runs 1x1 convolutions as linear layers, so the two stay together."""
    named = {
        "layers": seconds["convolution"] + seconds["linear"],
        "attention": seconds["attention"],
        "guard": seconds.get("softmax guard", 0.0),
    }
    return {**named, "rest": sum(seconds.values()) - sum(named.values())}


def work(component: dict) -> dict[str, float]:
    """What each group's time should follow, for one call."""
    parts = component["categories"]
    matrix = ("convolution", "linear", "attention")
    return {
        "layers": parts["convolution"]["flops"] + parts["linear"]["flops"],
        "attention": parts["attention"]["flops"],
        "guard": component.get("attention_scores", 0),  # older records do not have it
        "rest": sum(e["bytes"] for name, e in parts.items() if name not in matrix),
    }


def main() -> None:
    published, sd15_profile, sd15_counts = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    amount = {}
    for size in SIZES:
        settings = [f"workload.height={size}", f"workload.width={size}"]
        exp = config.override(config.load(CONFIG), ["workload.source=random-tiny-sd", *settings])
        amount[size] = work(counting.count(exp)["components"]["denoiser"])

    call_s: dict[str, dict[int, float]] = {}
    guard_s, guard_share = {}, {}
    for precision, events in published["denoiser_events_ms"].items():
        measured = grouped(summarise_events(events, repeats=1)["self_s"]["denoiser"])
        for guard in ("guard", "plain"):
            name = f"executorch-{precision}-{guard}"
            call_s[name] = {}
            for size in SIZES:
                parts = {g: s * amount[size][g] / amount[512][g] for g, s in measured.items()}
                if guard == "plain":
                    parts["guard"] = 0.0
                else:
                    guard_s.setdefault(precision, {})[size] = parts["guard"]
                    guard_share.setdefault(precision, {})[size] = parts["guard"] / sum(
                        parts.values()
                    )
                call_s[name][size] = sum(parts.values())

    # PyTorch keeps attention in one kernel and has no guard. Its speeds come from a profile of
    # Stable Diffusion 1.5 on the same kind of CPU, which has the same kinds of layers.
    seconds = sd15_profile["result"]["self_s"]
    component = sd15_counts["components"]["denoiser"]
    calls = sd15_profile["config"]["workload"]["steps"]
    before, done = grouped(seconds["denoiser"]), work(component)
    call_s["pytorch-fp32"] = {
        512: sum(s / (calls * done[g]) * amount[512][g] for g, s in before.items() if s)
    }
    # Both models have the same text encoder and VAE decoder, which stay in PyTorch.
    other = sum(seconds["text_encoder"].values()) + sum(seconds["vae_decoder"].values())
    result = {
        "call_s": call_s,
        "guard_s": guard_s,
        "guard_share": guard_share,
        "int8_speedup_of_a_call": {
            guard: {
                size: call_s[f"executorch-fp32-{guard}"][size]
                / call_s[f"executorch-int8-{guard}"][size]
                for size in SIZES
            }
            for guard in ("guard", "plain")
        },
        "image_s_25_guided_steps": {
            name: GUIDED_CALLS * by_size[512] + other for name, by_size in call_s.items()
        },
        "work_per_call": amount,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
