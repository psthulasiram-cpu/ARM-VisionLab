"""Tile the images of several galleries: a row per prompt, a column per version.

Usage: uv run scripts/contact_sheet.py FOLDER_OF_GALLERIES OUT.jpg [NAME ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

SIZE, LABEL = 192, 16


def main() -> None:
    folder, out = map(Path, sys.argv[1:3])
    names = sys.argv[3:] or sorted(p.name for p in folder.iterdir() if p.is_dir())
    records = [json.loads((folder / name / "record.json").read_text()) for name in names]
    prompts = [(i["id"], i["prompt"]) for i in records[0]["result"]["images"]]
    row = SIZE + LABEL
    sheet = Image.new("RGB", (SIZE * len(names), LABEL + row * len(prompts)), "white")
    draw = ImageDraw.Draw(sheet)
    for x, name in enumerate(names):
        draw.text((SIZE * x + 4, 2), name, fill="black")
        for y, (number, _) in enumerate(prompts):
            tile = Image.open(folder / name / f"{number}.png").resize((SIZE, SIZE), Image.LANCZOS)
            sheet.paste(tile, (SIZE * x, LABEL + row * y))
    for y, (number, prompt) in enumerate(prompts):
        draw.text((4, LABEL + row * y + SIZE + 2), f"{number}: {prompt}", fill="black")
    sheet.save(out, quality=85)


if __name__ == "__main__":
    main()
