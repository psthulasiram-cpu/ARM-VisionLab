"""Draw the figure of docs/fp16-attention.md from its records.

Usage: uv run --group plots scripts/plot_fp16_attention.py RECORDS_FOLDER OUT.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = (256, 384, 512, 768)
THREADS = 2
CPU = "Neoverse N2"
INT8, HALF = "executorch-int8-plain", "executorch-int8-fp16-attention"
# Name -> profiler categories, colour and hatch: the same as in plot_int8_puzzle.py.
GROUPS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "Convolution, linear": (("convolution", "linear"), "#0B3C5D", ""),
    "Attention": (("attention",), "#A9D3DE", ""),
    "Softmax guard": (("softmax guard",), "#C2185B", "////"),
    "Everything else": ((), "#D98E04", ""),
}
CALLS = {
    "executorch-int8-guard": "INT8, Arm's recipe",
    INT8: "INT8, guard removed",
    HALF: "INT8, FP16 attention",
    "pytorch-bf16": "PyTorch BF16",
}
IMAGES = {
    "executorch-int8-guard": "INT8, Arm's recipe",
    INT8: "INT8, guard removed",
    HALF: "INT8, FP16 attention",
    f"{HALF}-bf16-rest": "Same, BF16 decoder",
    "pytorch-bf16": "PyTorch BF16",
}
ERRORS = {
    "executorch-fp32-fp16-attention": "FP32, FP16 attention",
    "pytorch-bf16": "PyTorch BF16",
    INT8: "INT8, guard removed",
    HALF: "INT8, FP16 attention",
}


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
    """Only records from the CPU that the predictions were made for."""

    def on_cpu(name: str) -> list[dict[str, Any]]:
        return [r for r in records(folder / name) if r["hardware"]["cpu"] == CPU]

    found: dict[tuple[str, int], list[dict[str, float]]] = {}
    for r in on_cpu("profiles.jsonl"):
        if r["config"]["runtime"]["threads"] == THREADS:
            key = r["config"]["name"], r["config"]["workload"]["height"]
            found.setdefault(key, []).append(call_seconds(r))
    profiles = {
        key: {g: median(one[g] for one in all_) for g in GROUPS} for key, all_ in found.items()
    }
    images: dict[str, dict[str, list[float]]] = {}
    for r in on_cpu("timings.jsonl"):
        for run in r["result"]["runs"]:
            image = images.setdefault(r["config"]["name"], {"denoiser": [], "rest": []})
            image["denoiser"].append(run["components_s"]["denoiser"])
            image["rest"].append(run["total_s"] - run["components_s"]["denoiser"])
    errors: dict[str, list[float]] = {}
    for r in records(folder / "errors.jsonl"):  # accuracy, so both CPU types count
        for name, version in r["result"]["versions"].items():
            errors.setdefault(name, []).extend(row["with_prompt"] for row in version["calls_db"])
    predicted = json.loads((folder / "predictions.json").read_text())
    return {"profiles": profiles, "images": images, "errors": errors, "predicted": predicted}


def _label(ax: Any, x: float, row: int, text: str) -> None:
    clear = {"facecolor": "white", "edgecolor": "none", "pad": 1}  # no grid line through the text
    ax.text(x, row, text, va="center", fontweight="bold", bbox=clear)


def _rows(ax: Any, labels: Any) -> None:
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)


def draw_calls(ax: Any, profiles: dict[tuple[str, int], dict[str, float]]) -> None:
    for row, version in enumerate(CALLS):
        left = 0.0
        for group, seconds in profiles[version, 512].items():
            _, colour, hatch = GROUPS[group]
            label = group if row == 0 else None
            ax.barh(
                row, seconds, left=left, color=colour, hatch=hatch, edgecolor="white", label=label
            )
            left += seconds
        _label(ax, left + 0.05, row, f"{left:.1f} s")
    _rows(ax, CALLS.values())
    ax.set_xlim(0, 4.1)
    ax.set_xlabel("Seconds per denoiser call")
    ax.set_title("FP16 halves the time in attention")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.55, -0.24), ncols=2, columnspacing=1.2)


def draw_sizes(ax: Any, data: dict[str, Any]) -> None:
    profiles = data["profiles"]
    measured = [sum(profiles[INT8, s].values()) / sum(profiles[HALF, s].values()) for s in SIZES]
    predicted = [data["predicted"]["speedup_of_a_call"][str(s)] for s in SIZES]
    ax.plot(SIZES, predicted, color="black", linestyle="--", linewidth=1, label="predicted")
    ax.plot(SIZES, measured, color="black", marker="o", linestyle="none", label="measured")
    ax.legend(loc="upper left", handlelength=1.6)
    ax.set_xticks(SIZES, [str(s) for s in SIZES])
    ax.set_xlim(210, 814)
    ax.set_ylim(1, 1.8)
    ax.set_yticks((1, 1.2, 1.4, 1.6, 1.8), ("1.0x", "1.2x", "1.4x", "1.6x", "1.8x"))
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Image width and height (pixels)")
    ax.set_ylabel("Speedup of one call")
    ax.set_title("The gain grows with image size")


def draw_errors(ax: Any, errors: dict[str, list[float]]) -> None:
    for row, version in enumerate(ERRORS):
        values = sorted(errors[version])
        shifts = [0.09 * ((i % 5) - 2) for i in range(len(values))]
        ax.plot(
            values,
            [row + s for s in shifts],
            color="#6B6B6B",
            marker="o",
            markersize=3,
            linestyle="none",
        )
        ax.plot([median(values)] * 2, [row - 0.36, row + 0.36], color="black", linewidth=2)
    _rows(ax, ERRORS.values())
    ax.set_xlabel("Signal-to-noise of one call (dB, higher = closer)")
    ax.set_title("It adds little to INT8's own error")


def draw_images(ax: Any, images: dict[str, dict[str, list[float]]]) -> None:
    for row, version in enumerate(IMAGES):
        denoiser, rest = (median(images[version][part]) for part in ("denoiser", "rest"))
        labels = ("Denoiser", "Decoder and text encoder") if row == 0 else (None, None)
        ax.barh(row, denoiser, color="#4D4D4D", edgecolor="white", label=labels[0])
        ax.barh(row, rest, left=denoiser, color="#C4C4C4", edgecolor="white", label=labels[1])
        _label(ax, denoiser + rest + 0.5, row, f"{denoiser + rest:.0f} s")
    _rows(ax, IMAGES.values())
    ax.set_xlim(0, 48)
    ax.set_xlabel("Seconds per four-step image")
    ax.set_title("With a BF16 decoder it is the fastest")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.3, -0.24), ncols=2, columnspacing=1.2)


def draw(data: dict[str, Any]) -> Any:
    plt.rcParams.update(
        {"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 9}
        | {"axes.titlesize": 10, "axes.titlelocation": "left", "legend.fontsize": 8.5}
        | {"axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.8}
        | {"legend.frameon": False}
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0), width_ratios=(1.1, 1), layout="constrained")
    draw_calls(axes[0, 0], data["profiles"])
    draw_sizes(axes[0, 1], data)
    draw_images(axes[1, 0], data["images"])
    draw_errors(axes[1, 1], data["errors"])
    return fig


def main() -> None:
    folder, out = map(Path, sys.argv[1:3])
    draw(load(folder)).savefig(out, dpi=200)


if __name__ == "__main__":
    main()
