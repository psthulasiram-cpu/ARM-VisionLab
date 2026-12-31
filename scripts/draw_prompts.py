"""Draw captions at random from COCO's annotations, one per photograph.

Usage: uv run scripts/draw_prompts.py captions_val2014.json 500 > prompts/coco-val2014.tsv
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SEED = 0
HEADER = """\
# Captions of 500 photographs, drawn at random by scripts/draw_prompts.py and not selected.
# Source: COCO Captions, validation set 2014, https://cocodataset.org, licence CC BY 4.0.
# Only white space was changed. Columns: COCO's annotation number (also the image's seed), caption.
"""


def main() -> None:
    annotations = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["annotations"]
    captions = defaultdict(list)
    for a in sorted(annotations, key=lambda a: a["id"]):
        captions[a["image_id"]].append(a)
    rng = random.Random(SEED)
    photographs = rng.sample(sorted(captions), int(sys.argv[2]))
    chosen = [rng.choice(captions[p]) for p in photographs]
    lines = [f"{a['id']}\t{' '.join(a['caption'].split())}\n" for a in chosen]
    sys.stdout.write(HEADER + "".join(lines))


if __name__ == "__main__":
    main()
