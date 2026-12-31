"""Judge images made from the same prompts by different versions of a model.

Two questions need two kinds of measure. Is the image good? PickScore and CLIP score judge one
image against its prompt. Did the image change? LPIPS and PSNR compare two images, so they show
that a picture moved, not that it got worse.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor

Record = dict[str, Any]
BATCH = 8


class QualityError(ValueError):
    pass


@dataclass(frozen=True)
class Scorer:
    """A CLIP model that rates how well an image fits a prompt, pinned to one commit."""

    model: str
    revision: str
    processor: str
    processor_revision: str


SCORERS = {
    # Trained on people's choices between pairs of generated images (Kirstain et al., 2023).
    "pickscore": Scorer(
        "yuvalkirstain/PickScore_v1",
        "a4e4367c6dfa7288a00c550414478f865b875800",
        "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        "1c2b8495b28150b8a4922ee1c8edee224c284c0c",
    ),
    "clip_score": Scorer(
        "openai/clip-vit-large-patch14",
        "32bd64288804d66eefd0ccbe215aa642df71cc41",
        "openai/clip-vit-large-patch14",
        "32bd64288804d66eefd0ccbe215aa642df71cc41",
    ),
}


def read_prompts(path: Path, rows: str) -> list[tuple[int, str]]:
    """Rows such as "1-24" of a file with a number and a prompt per line. '#' starts a comment.

    The number is also the image's seed, so every version starts from the same noise.
    """
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if x and x[0] != "#"]
    first, _, last = rows.partition("-")
    if not first.isdigit() or (last and not last.isdigit()):
        raise QualityError(f"rows {rows!r}: write them as 5 or 1-24")
    start, stop = int(first), int(last or first)
    if not 1 <= start <= stop <= len(lines):
        raise QualityError(f"rows {rows!r}: {path} has rows 1-{len(lines)}")
    split = (line.split("\t", 1) for line in lines[start - 1 : stop])
    return [(int(number), prompt) for number, prompt in split]


def agreement(model: Any, inputs: dict[str, Tensor]) -> tuple[list[float], list[float]]:
    """Scores of each image with its own prompt, and with the next image's prompt as a check."""
    import torch

    with torch.inference_mode():
        out = model(**inputs)
        scale = model.logit_scale.exp()
        scores = scale * out.image_embeds @ out.text_embeds.T
    size = len(scores)
    own = [float(scores[i, i]) for i in range(size)]
    return own, [float(scores[i, (i + 1) % size]) for i in range(size)]


def psnr_db(a: Tensor, b: Tensor) -> float | None:
    """Peak signal-to-noise ratio of two 8-bit images; None when they are identical."""
    error = (a.double() - b.double()).square().mean().item()
    return 10 * math.log10(255**2 / error) if error else None


@cache
def _lpips_network() -> Any:
    import torch
    from torchmetrics.functional.image import lpips as library

    network = library._NoTrainLpips(net="alex", pretrained=False)
    # TorchMetrics cannot load its own small weights file with a recent PyTorch, which refuses the
    # file's old format. The file comes with the package, so loading it is as safe as its code.
    path = Path(library.__file__).with_name("lpips_models") / "alex.pth"
    weights = torch.load(path, map_location="cpu", weights_only=False)
    unused = network.load_state_dict(weights, strict=False).unexpected_keys
    if unused or len(weights) != len(network.lins):
        raise QualityError("the LPIPS weights do not fit the network")
    return network.eval()


def lpips(a: Tensor, b: Tensor) -> list[float]:
    """Learned perceptual distance (Zhang et al., 2018) between pairs of 8-bit images."""
    import torch

    with torch.inference_mode():
        x, y = (t.float() / 127.5 - 1 for t in (a, b))
        return [float(d) for d in _lpips_network()(x, y).reshape(-1)]


def _load(folder: Path) -> tuple[Record, Tensor]:
    """A gallery's record and its images, checked against each other."""
    import numpy as np
    import torch
    from PIL import Image

    record: Record = json.loads((folder / "record.json").read_text())
    pixels = [
        torch.from_numpy(np.array(Image.open(folder / f"{image['id']}.png")))
        for image in record["result"]["images"]
    ]
    return record, torch.stack(pixels).permute(0, 3, 1, 2)


def _judge(scorer: Scorer, galleries: dict[str, tuple[Record, Tensor]]) -> dict[str, Any]:
    from transformers import CLIPImageProcessorPil, CLIPModel, CLIPTokenizer

    pinned = {"revision": scorer.processor_revision}
    model = CLIPModel.from_pretrained(scorer.model, revision=scorer.revision).float().eval()
    prepare = CLIPImageProcessorPil.from_pretrained(scorer.processor, **pinned)
    tokenizer = CLIPTokenizer.from_pretrained(scorer.processor, **pinned)
    found = {}
    for name, (record, pixels) in galleries.items():
        prompts = [image["prompt"] for image in record["result"]["images"]]
        own: list[float] = []
        other: list[float] = []
        for i in range(0, len(prompts), BATCH):
            text = tokenizer(
                prompts[i : i + BATCH],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            images = prepare(images=list(pixels[i : i + BATCH]), return_tensors="pt")
            scores = agreement(model, {**text, "pixel_values": images["pixel_values"]})
            own += scores[0]
            other += scores[1]
        found[name] = {"own_prompt": own, "other_prompt": other}
    return found


def score(folders: Sequence[Path], references: Sequence[str]) -> list[Record]:
    """Each gallery's record with scores for every image, in the order of its prompts."""
    galleries = {folder.name: _load(folder) for folder in folders}
    if len(galleries) != len(folders):
        raise QualityError("two folders have the same name")
    if missing := set(references) - set(galleries):
        raise QualityError(f"not among the folders: {', '.join(sorted(missing))}")
    asked = {
        name: [(image["id"], image["prompt"]) for image in record["result"]["images"]]
        for name, (record, _) in galleries.items()
    }
    if len({tuple(prompts) for prompts in asked.values()}) != 1:
        raise QualityError("the galleries were made from different prompts")
    judged = {name: _judge(scorer, galleries) for name, scorer in SCORERS.items()}
    found = []
    for name, (record, pixels) in galleries.items():
        distance = {
            reference: {
                "lpips": lpips(galleries[reference][1], pixels),
                "psnr_db": [
                    psnr_db(a, b) for a, b in zip(galleries[reference][1], pixels, strict=True)
                ],
            }
            for reference in references
            if reference != name
        }
        scores = {scorer: result[name] for scorer, result in judged.items()}
        found.append(
            {
                "gallery": name,
                **record,
                "scorers": {scorer: asdict(s) for scorer, s in SCORERS.items()},
                "scores": scores,
                "distance": distance,
            }
        )
    return found
