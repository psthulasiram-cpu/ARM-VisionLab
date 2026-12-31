"""Draw the figure of docs/image-quality.md from its records.

Usage: uv run --group plots scripts/plot_image_quality.py SCORES.jsonl PREDICTIONS.json OUT.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyse_image_quality import EQUAL_TIME, MARGIN, ORIGINAL, Gallery, contrast, load

from armvisionlab import stats

# Seconds per image on a Neoverse N2 with two threads: two denoiser calls per step, plus the rest.
CALL_S, REST_S = {"bf16": 2.049, "mix": 1.554}, 11.2
LOOK = {
    "bf16": ("PyTorch BF16", "#0B3C5D", "o"),
    "mix": ("The mix: INT8, FP16, BF16", "#C2185B", "s"),
}


def parts(name: str) -> tuple[str, int]:
    version, steps = name.split("-")[:2]
    return version, int(steps)


def seconds(name: str) -> float:
    version, steps = parts(name)
    return 2 * steps * CALL_S[version] + REST_S


def _relative(found: dict[str, Gallery], version: str) -> list[tuple[str, stats.Estimate]]:
    """Each step count of one version: its score minus the original's, prompt by prompt."""
    names = sorted(n for n in found if n.startswith(version) and not n.endswith("nudged"))
    return [(n, contrast(found, ORIGINAL, n, "pickscore")) for n in names]


def draw_time(ax: Any, found: dict[str, Gallery]) -> None:
    ax.axhline(0, color="black", linewidth=1)
    ax.axhline(-MARGIN, color="black", linewidth=0.8, linestyle=":")
    for version, (title, colour, marker) in LOOK.items():
        rows = _relative(found, version)
        x, e = [seconds(n) for n, _ in rows], [v for _, v in rows]
        y = [v.value for v in e]
        ax.fill_between(x, [v.low for v in e], [v.high for v in e], color=colour, alpha=0.15, lw=0)
        ax.plot(x, y, color=colour, marker=marker, markersize=5.5, linewidth=1.6, label=title)
        for (name, _), xx, yy in zip(rows, x, y, strict=True):
            up = version == "mix"
            ax.annotate(
                str(parts(name)[1]),
                (xx, yy),
                xytext=(-8 if up else 8, 6 if up else -13),
                textcoords="offset points",
                ha="center",
                color=colour,
                fontweight="bold",
            )
    ax.text(31, 0.004, "original (FP32, 309 s)", va="bottom", fontsize=8.5)
    ax.text(121, -MARGIN, "52.5 of 100 prefer the original", ha="right", va="top", fontsize=8.5)
    ax.set_xlim(30, 122)
    ax.set_xlabel(
        "Seconds per image (Neoverse N2, two threads). Numbers are steps, bands 95% intervals"
    )
    ax.set_ylabel("PickScore, minus the original's")
    ax.legend(loc="lower right")
    ax.set_title("In the same time, the mix's pictures score higher")


def draw_pairs(ax: Any, found: dict[str, Gallery], predicted: dict[str, float]) -> None:
    labels = []
    for row, (baseline, candidate) in enumerate(EQUAL_TIME.items()):
        e = contrast(found, baseline, candidate, "pickscore")
        ax.plot([e.low, e.high], [row, row], color="black", linewidth=1.4)
        measured = {"label": "measured"} if row == 0 else {}
        ax.plot(e.value, row, color="black", marker="D", markersize=5, linestyle="none", **measured)
        guess = {"label": "predicted"} if row == 0 else {}
        look = {"marker": "o", "markersize": 6.5, "markerfacecolor": "white", "linestyle": "none"}
        ax.plot(predicted[baseline], row + 0.24, color="black", **look, **guess)
        steps = f"{parts(candidate)[1]} against {parts(baseline)[1]} steps"
        labels.append(f"{seconds(candidate):.0f} s: {steps}")
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.margins(y=0.15)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("PickScore, mix minus BF16\n(right of 0 = the mix is better)")
    ax.legend(
        loc="lower right",
        handletextpad=0.2,
        borderaxespad=0.1,
        frameon=True,
        framealpha=1,
        edgecolor="none",
    )
    ax.set_title("The gains are small, and were predicted")


def draw_change(ax: Any, found: dict[str, Gallery]) -> None:
    ax.axhline(0, color="black", linewidth=1)
    for version, (_, colour, marker) in LOOK.items():
        for name, e in _relative(found, version):
            values = found[name].distance[ORIGINAL]
            moved = sum(values) / len(values)
            ax.plot([moved, moved], [e.low, e.high], color=colour, linewidth=1)
            ax.plot(moved, e.value, color=colour, marker=marker, markersize=5.5)
            # Above the point for the mix and for the one that has no room below it.
            above = version == "mix" or name == "bf16-25"
            ax.annotate(
                str(parts(name)[1]),
                (moved, e.value),
                xytext=(5, 4 if above else -11),
                textcoords="offset points",
                color=colour,
                fontweight="bold",
            )
    ax.margins(x=0.12)
    ax.set_xlabel("How far the picture moved\n(LPIPS to the original)")
    ax.set_ylabel("PickScore, minus the original's")
    ax.set_title("A changed picture need not be worse")


def draw(found: dict[str, Gallery], predicted: dict[str, float]) -> Any:
    plt.rcParams.update(
        {"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5}
        | {"axes.titlesize": 10, "axes.titlelocation": "left", "legend.fontsize": 9}
        | {"axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
    )
    fig = plt.figure(figsize=(7.4, 6.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.15, 1))
    top = fig.add_subplot(grid[0, :])
    draw_time(top, found)
    draw_pairs(fig.add_subplot(grid[1, 0]), found, predicted)
    draw_change(fig.add_subplot(grid[1, 1]), found)
    return fig


def main() -> None:
    scores, predictions, out = map(Path, sys.argv[1:4])
    predicted = json.loads(predictions.read_text())["equal_time"]
    draw(load([scores]), predicted).savefig(out, dpi=200)


if __name__ == "__main__":
    main()
