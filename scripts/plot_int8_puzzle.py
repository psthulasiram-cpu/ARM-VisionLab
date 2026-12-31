"""Draw the main figure of docs/int8-puzzle.md from its records.

Usage: uv run --group plots scripts/plot_int8_puzzle.py results/exploratory/int8-puzzle OUT.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = (256, 384, 512)
THREADS = 2
VERSIONS = {
    "executorch-fp32-guard": "ExecuTorch FP32",
    "executorch-fp32-plain": "without the guard",
    "executorch-int8-guard": "ExecuTorch INT8 (Arm's recipe)",
    "executorch-int8-plain": "without the guard",
    "pytorch-fp32": "PyTorch FP32",
    "pytorch-bf16": "PyTorch BF16",
}
ROWS = (0, 1, 2.3, 3.3, 4.6, 5.6)
# Name -> profiler categories, colour and hatch.
GROUPS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "Convolution and linear layers": (("convolution", "linear"), "#0B3C5D", ""),
    "Attention": (("attention",), "#A9D3DE", ""),
    "Softmax guard": (("softmax guard",), "#C2185B", "////"),
    "Everything else": ((), "#D98E04", ""),
}
LABELLED = ("executorch-int8-guard", "executorch-int8-plain", "pytorch-bf16")


def records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def call_seconds(record: dict[str, Any]) -> dict[str, float]:
    """One denoiser call, by group. PyTorch profiles a whole image, so divide by its calls."""
    parts = record["result"]["self_s"]["denoiser"]
    workload, runtime = record["config"]["workload"], record["config"]["runtime"]
    calls = workload["steps"] if runtime["backend"] == "pytorch-eager" else 1
    named = {g: sum(parts.get(c, 0.0) for c in cats) for g, (cats, _, _) in GROUPS.items()}
    named["Everything else"] = sum(parts.values()) - sum(named.values())
    return {g: s / calls for g, s in named.items()}


def load(folder: Path) -> dict[str, Any]:
    profiles: dict[tuple[str, int], dict[str, float]] = {}
    for r in records(folder / "profiles.jsonl"):
        if r["config"]["runtime"]["threads"] == THREADS:
            # The 512x512 profiles were made twice. Keep the later ones, from the size sweep.
            profiles[r["config"]["name"], r["config"]["workload"]["height"]] = call_seconds(r)
    predicted = json.loads((folder / "predictions.json").read_text())["int8_speedup_of_a_call"]
    return {"profiles": profiles, "predicted": predicted}


def draw(data: dict[str, Any]) -> Any:
    plt.rcParams.update(
        {"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 9}
        | {"axes.titlesize": 10, "axes.titlelocation": "left", "legend.fontsize": 8.5}
        | {"axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.8}
    )
    fig, (bars, lines) = plt.subplots(
        1, 2, figsize=(7.7, 3.7), width_ratios=(1.5, 1), layout="constrained"
    )
    profiles = data["profiles"]
    for row, version in zip(ROWS, VERSIONS, strict=True):
        left = 0.0
        for group, seconds in profiles[version, 512].items():
            _, colour, hatch = GROUPS[group]
            bars.barh(row, seconds, left=left, color=colour, hatch=hatch, edgecolor="white")
            left += seconds
        if version in LABELLED:
            bars.text(left + 0.08, row, f"{left:.1f} s", va="center", fontweight="bold")
    bars.set_yticks(ROWS, VERSIONS.values())
    bars.tick_params(axis="y", length=0)
    bars.invert_yaxis()
    bars.set_xlim(0, 7.2)
    bars.set_xticks(range(8))
    bars.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    bars.set_axisbelow(True)
    bars.set_xlabel("Seconds per denoiser call (512x512, two threads)")
    bars.set_title("Over a third of INT8 time is an unneeded check")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=colour, hatch=hatch, edgecolor="white")
        for _, colour, hatch in GROUPS.values()
    ]
    fig.legend(handles, GROUPS, loc="outside lower center", ncols=4, frameon=False)

    for guard, label, colour, marker, offset, side in (
        ("plain", "Guard removed", "black", "o", (6, 6), "left"),
        ("guard", "Guard kept", "#6B6B6B", "s", (-6, -13), "right"),
    ):
        speedup = [
            sum(profiles[f"executorch-fp32-{guard}", s].values())
            / sum(profiles[f"executorch-int8-{guard}", s].values())
            for s in SIZES
        ]
        predicted = [data["predicted"][guard][str(s)] for s in SIZES]
        lines.plot(SIZES, predicted, color=colour, linestyle="--", linewidth=1)
        lines.plot(SIZES, speedup, color=colour, marker=marker, linestyle="none", markersize=6)
        middle = (SIZES[1], speedup[1])
        lines.annotate(label, middle, offset, textcoords="offset points", color=colour, ha=side)
    lines.plot([], [], color="black", linestyle="--", linewidth=1, label="predicted")
    lines.plot([], [], color="black", marker="o", linestyle="none", label="measured")
    lines.legend(loc="lower left", frameon=False, handlelength=1.6)
    lines.set_xticks(SIZES, [f"{s}x{s}" for s in SIZES])
    lines.set_xlim(226, 542)
    lines.set_ylim(1, 4)
    lines.set_yticks((1, 2, 3, 4), ("1x", "2x", "3x", "4x"))
    lines.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    lines.set_axisbelow(True)
    lines.set_xlabel("Image size (pixels)")
    lines.set_ylabel("INT8 speedup over FP32, one call")
    lines.set_title("INT8 helps less as images grow")
    return fig


def main() -> None:
    folder, out = map(Path, sys.argv[1:3])
    draw(load(folder)).savefig(out, dpi=200)


if __name__ == "__main__":
    main()
