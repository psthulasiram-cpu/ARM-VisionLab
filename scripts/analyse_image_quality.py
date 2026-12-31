"""Compare the versions of docs/image-quality.md, prompt by prompt.

Usage: uv run scripts/analyse_image_quality.py SCORES.jsonl ... [PREDICTIONS.json]
   or: uv run scripts/analyse_image_quality.py --times TIMINGS.jsonl ...
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from armvisionlab import report, stats

ORIGINAL, MIX = "fp32-25", "mix-25"
# The mix makes four steps in the time that BF16 needs for three.
EQUAL_TIME = {"bf16-06": "mix-08", "bf16-09": "mix-12", "bf16-12": "mix-16", "bf16-19": "mix-25"}
EQUAL_STEPS = {"fp32-25": ("bf16-25", "mix-25"), "bf16-12": ("mix-12",)}
# A PickScore difference d predicts that a share 1 / (1 + exp(-d)) of people prefer the image. At
# -0.1, 52.5 of 100 would prefer the original.
MARGIN = 0.1


@dataclass
class Gallery:
    config_hash: str
    prompts: list[tuple[int, str]] = field(default_factory=list)
    scores: dict[str, list[float]] = field(default_factory=dict)
    distance: dict[str, list[float]] = field(default_factory=dict)  # LPIPS, by reference
    seconds: list[float] = field(default_factory=list)


def load(paths: Sequence[Path]) -> dict[str, Gallery]:
    """Join the parts of each gallery, after checking that they belong together."""
    records = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    for what in ("evidence", "scorers"):
        assert len({json.dumps(r[what], sort_keys=True) for r in records}) == 1, f"mixed {what}"
    assert len({r["environment"]["git_commit"] for r in records}) == 1, "mixed commits"
    found: dict[str, Gallery] = {}
    for r in records:
        gallery = found.setdefault(r["gallery"], Gallery(r["config_hash"]))
        assert gallery.config_hash == r["config_hash"], f"mixed settings in {r['gallery']}"
        gallery.prompts += [(i["id"], i["prompt"]) for i in r["result"]["images"]]
        gallery.seconds += [i["total_s"] for i in r["result"]["images"]]
        for scorer, values in r["scores"].items():
            gallery.scores.setdefault(scorer, []).extend(values["own_prompt"])
            gallery.scores.setdefault(f"{scorer}, wrong prompt", []).extend(values["other_prompt"])
        for reference, values in r["distance"].items():
            gallery.distance.setdefault(reference, []).extend(values["lpips"])
    first = next(iter(found.values())).prompts
    assert all(g.prompts == first for g in found.values()), "galleries have different prompts"
    assert len(set(first)) == len(first), "a prompt appears twice"
    return found


def contrast(
    galleries: dict[str, Gallery], baseline: str, candidate: str, scorer: str
) -> stats.Estimate:
    """Mean score of the candidate minus the baseline, over the same prompts."""
    return stats.mean_difference(
        galleries[baseline].scores[scorer], galleries[candidate].scores[scorer]
    )


def preferred(difference: float) -> float:
    """Share of people predicted to prefer the candidate, from a PickScore difference."""
    return 1 / (1 + math.exp(-difference))


def verdict(e: stats.Estimate) -> str:
    return "better" if e.low > 0 else "worse" if e.high < 0 else "no clear difference"


def show(galleries: dict[str, Gallery], pairs: Any) -> None:
    for baseline, candidate in pairs:
        cells = []
        for scorer in ("pickscore", "clip_score"):
            e = contrast(galleries, baseline, candidate, scorer)
            cells.append(f"{e.value:+.3f} [{e.low:+.3f}, {e.high:+.3f}]")
        e = contrast(galleries, baseline, candidate, "pickscore")
        share = f"{100 * preferred(e.value):.1f}%"
        print(
            f"  {candidate:14s} - {baseline:8s} {cells[0]}  {share:6s} {verdict(e):20s} {cells[1]}"
        )


def advantage(galleries: dict[str, Gallery], baseline: str) -> list[float]:
    """For each prompt, the mix's PickScore minus BF16's in the same time."""
    mix, bf16 = (galleries[n].scores["pickscore"] for n in (EQUAL_TIME[baseline], baseline))
    return [m - b for m, b in zip(mix, bf16, strict=True)]


def show_times(paths: Sequence[Path]) -> None:
    """Whether the pairs that should take equal time do, on each type of CPU."""
    records = report.read(paths)
    for cpu in sorted({r["hardware"]["cpu"] for r in records}):
        here = [r for r in records if r["hardware"]["cpu"] == cpu]
        print(f"{cpu}, {len({r['run_id'] for r in here})} machine(s): median seconds per image")
        for pair in EQUAL_TIME.items():
            bf16, mix = (
                report.nested([r for r in here if r["config"]["name"] == n], lambda x: x["total_s"])
                for n in pair
            )
            e = stats.speedup(mix, bf16)
            print(
                f"  {pair[0]} {stats.centre(bf16):6.1f}   {pair[1]} {stats.centre(mix):6.1f}"
                f"   mix over BF16 {e.value:.3f} [{e.low:.3f}, {e.high:.3f}]"
            )


def main() -> None:
    if sys.argv[1] == "--times":
        show_times([Path(a) for a in sys.argv[2:]])
        return
    paths = [Path(a) for a in sys.argv[1:]]
    predictions = [json.loads(p.read_text()) for p in paths if p.suffix == ".json"]
    galleries = load([p for p in paths if p.suffix != ".json"])
    count = len(galleries[ORIGINAL].prompts)
    print(f"{count} prompts, one image each\n")
    print("Mean score:   PickScore  wrong prompt | CLIP score | LPIPS to original, to the mix")
    for name, g in sorted(galleries.items()):
        mean = {k: sum(v) / count for k, v in (g.scores | g.distance).items()}
        distances = [f"{mean[r]:.3f}" if r in mean else "  -  " for r in (ORIGINAL, MIX)]
        print(
            f"  {name:14s} {mean['pickscore']:7.3f}  {mean['pickscore, wrong prompt']:7.3f} |"
            f" {mean['clip_score']:7.3f} | {'  '.join(distances)}"
        )
    print("\nCandidate - baseline: PickScore, predicted preference, verdict, CLIP score")
    print("Controls: the first must be clearly worse, the second must not differ")
    show(galleries, [("bf16-25", "bf16-06"), (MIX, f"{MIX}-nudged")])
    print("Equal steps")
    show(galleries, [(b, c) for b, cs in EQUAL_STEPS.items() for c in cs])
    print("Equal time")
    show(galleries, EQUAL_TIME.items())
    e = contrast(galleries, ORIGINAL, MIX, "pickscore")
    print(f"\nThe mix is {'' if e.low > -MARGIN else 'NOT shown to be '}as good as the original,")
    print(f"within {MARGIN} PickScore: the interval reaches {e.low:+.3f}")
    first, *_, last = EQUAL_TIME
    e = stats.mean_difference(advantage(galleries, last), advantage(galleries, first))
    print("Advantage in the shortest time minus advantage in the longest:", end=" ")
    print(f"{e.value:+.3f} [{e.low:+.3f}, {e.high:+.3f}]")
    moved = {n: sum(galleries[n].distance[ORIGINAL]) / count for n in (MIX, "bf16-25")}
    print(f"LPIPS to the original, mix over BF16: {moved[MIX] / moved['bf16-25']:.1f} times")
    for prediction in predictions:
        print("Predicted and measured, equal time")
        for baseline, value in prediction["equal_time"].items():
            e = contrast(galleries, baseline, EQUAL_TIME[baseline], "pickscore")
            inside = "inside" if e.low <= value <= e.high else "OUTSIDE"
            print(f"  {EQUAL_TIME[baseline]} - {baseline}: {value:+.3f}, {e.value:+.3f} ({inside})")


if __name__ == "__main__":
    main()
