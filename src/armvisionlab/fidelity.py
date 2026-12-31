"""How far a faster denoiser is from the reference, one call at a time.

Finished images are a poor test of INT8, which turns a rounding-sized change into a visible one.
So here every version gets the exact inputs that the reference denoiser saw while making an image.
Only the outputs of single calls are compared, and no error can feed into the next call.
"""

from __future__ import annotations

import gc
import math
from statistics import median
from typing import Any

import torch

from .config import Experiment
from .workloads.latent_diffusion import LatentDiffusion


def signal_to_noise_db(reference: torch.Tensor, other: torch.Tensor) -> float:
    """Higher is closer. Every 10 dB is ten times less squared error; identical is infinity."""
    error = (reference - other).float().pow(2).mean().item()
    return 10 * math.log10(reference.float().pow(2).mean().item() / error) if error else math.inf


def _finite(decibels: float) -> float | None:
    """JSON has no infinity, so null stands for identical."""
    return decibels if math.isfinite(decibels) else None


def _recorded_calls(exp: Experiment, every: int) -> list[tuple[int, tuple[Any, ...], Any]]:
    """Every n-th denoiser call of the reference: step number, inputs and output."""
    model = LatentDiffusion(exp)
    calls: list[tuple[int, tuple[Any, ...], Any]] = []
    original = model._denoise

    def recording(*inputs: Any) -> Any:
        out = original(*inputs)
        calls.append((len(calls), tuple(x.clone() for x in inputs), out.float().clone()))
        return out

    model._denoise = recording  # type: ignore[assignment,method-assign]
    model.generate()
    return calls[::every]


@torch.inference_mode()
def compare(reference: Experiment, candidates: list[Experiment], every: int) -> dict[str, Any]:
    calls = _recorded_calls(reference, every)
    guided = reference.workload.guidance_scale > 1.0
    scale = reference.workload.guidance_scale

    def outputs(predicted: torch.Tensor) -> list[torch.Tensor]:
        """What to compare: each branch alone, then the guided mix that the sampler uses."""
        if not guided:
            return [predicted]
        without, with_prompt = predicted.float().chunk(2)
        return [without, with_prompt, without + scale * (with_prompt - without)]

    names = ["without_prompt", "with_prompt", "guided"] if guided else ["only"]
    found: dict[str, Any] = {}
    for exp in candidates:
        gc.collect()  # drop the previous version's weights
        model = LatentDiffusion(exp)
        rows: list[dict[str, float]] = []
        for _, inputs, expected in calls:
            pairs = zip(outputs(expected), outputs(model._denoise(*inputs)), strict=True)
            rows.append(dict(zip(names, (signal_to_noise_db(a, b) for a, b in pairs), strict=True)))
        found[exp.name] = {
            "config_hash": exp.config_hash,
            "median_db": {n: _finite(median(row[n] for row in rows)) for n in names},
            "calls_db": [{n: _finite(value) for n, value in row.items()} for row in rows],
        }
        del model
    return {"steps_compared": [step for step, _, _ in calls], "versions": found}
