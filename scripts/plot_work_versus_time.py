"""Compare each operator group's share of arithmetic, data and time.

Usage: uv run --group plots scripts/plot_work_versus_time.py COUNTS.json PROFILE.json OUT.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = {
    "Convolution": ("convolution",),
    "Linear": ("linear",),
    "Attention": ("attention",),
    "Everything else": None,
}
COLOURS = ("#0B3C5D", "#3E8FB0", "#A9D3DE", "#D98E04")
INK = ("white", "black", "black", "black")
COMPONENTS = (("denoiser", "Denoiser"), ("vae_decoder", "VAE decoder"))
MEASURES = ("Arithmetic", "Data", "Time")


def grouped(values: dict[str, float]) -> list[float]:
    """Percentages in GROUPS order."""
    total = sum(values.values())
    named = [sum(values.get(c, 0.0) for c in cats) for cats in GROUPS.values() if cats]
    return [100 * v / total for v in (*named, total - sum(named))]


def shares(counts: dict[str, Any], profile: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    out = {}
    for key, _ in COMPONENTS:
        cats = counts["components"][key]["categories"]
        out[key] = {
            "Arithmetic": grouped({c: e["flops"] for c, e in cats.items()}),
            "Data": grouped({c: e["bytes"] for c, e in cats.items()}),
            "Time": grouped(profile["result"]["self_s"][key]),
        }
    return out


def draw(data: dict[str, dict[str, list[float]]]) -> Any:
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, layout="constrained")
    for ax, (key, title) in zip(axes, COMPONENTS, strict=True):
        for row, measure in enumerate(MEASURES):
            left = 0.0
            for name, colour, ink, value in zip(
                GROUPS, COLOURS, INK, data[key][measure], strict=True
            ):
                label = name if ax is axes[0] and row == 0 else None
                ax.barh(row, value, left=left, color=colour, edgecolor="white", label=label)
                if value >= 6:
                    x = left + value / 2
                    ax.text(x, row, f"{value:.0f}", color=ink, ha="center", va="center")
                left += value
        ax.set_yticks(range(len(MEASURES)), MEASURES)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(title, loc="left", fontsize=11)
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("Share of each component's total (%)")
    fig.legend(loc="outside lower center", ncols=4, frameon=False, fontsize=10)
    return fig


def main() -> None:
    counts, profile, out = sys.argv[1:4]
    data = shares(json.loads(Path(counts).read_text()), json.loads(Path(profile).read_text()))
    draw(data).savefig(out, dpi=200)


if __name__ == "__main__":
    main()
