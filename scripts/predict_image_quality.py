"""Predict the comparisons of docs/image-quality.md from the pilot, before the main run.

The model has two parts: quality grows with the number of steps as -a / steps^2, because the
sampler is a second-order method, and INT8 costs the same at any number of steps.

Usage: uv run scripts/predict_image_quality.py PILOT.jsonl > PREDICTIONS.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from analyse_image_quality import EQUAL_TIME, load


def main() -> None:
    galleries = load([Path(sys.argv[1])])
    names = sorted(n for n in galleries if not n.endswith("nudged"))
    steps = {n: int(n.split("-")[1]) for n in names}
    scores = [np.mean(galleries[n].scores["pickscore"]) for n in names]
    parts = [[1.0, -1 / steps[n] ** 2, float(n.startswith("mix"))] for n in names]
    (_, a, int8), *_ = np.linalg.lstsq(np.array(parts), np.array(scores), rcond=None)

    def predicted(baseline: str) -> float:
        few, many = steps[baseline], steps[EQUAL_TIME[baseline]]
        return float(a * (1 / few**2 - 1 / many**2) + int8)

    found = {
        "model": "score = best - a / steps^2 + int8 for the mix",
        "prompts_in_pilot": len(galleries[names[0]].prompts),
        "a": float(a),
        "int8": float(int8),
        "equal_time": {baseline: predicted(baseline) for baseline in EQUAL_TIME},
    }
    print(json.dumps(found, indent=2))


if __name__ == "__main__":
    main()
