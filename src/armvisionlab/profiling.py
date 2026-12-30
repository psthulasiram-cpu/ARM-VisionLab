"""Where time goes, by operator. Kept apart from timing, because profiling slows the run."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

from . import operators
from .workloads.latent_diffusion import LatentDiffusion

_SCOPE = "avl::"


def _scope(module: Any, name: str) -> list[Any]:
    """Mark everything a module does with its component name."""
    active: list[Any] = []

    def enter(*_: Any) -> None:
        span = torch.profiler.record_function(_SCOPE + name)
        span.__enter__()  # type: ignore[no-untyped-call]
        active.append(span)

    def leave(*_: Any) -> None:
        active.pop().__exit__(None, None, None)

    return [module.register_forward_pre_hook(enter), module.register_forward_hook(leave)]


def _component(event: Any) -> str:
    while event is not None:
        if event.name.startswith(_SCOPE):
            return str(event.name[len(_SCOPE) :])
        event = event.cpu_parent
    return "outside"


def profile(model: LatentDiffusion, repeats: int) -> dict[str, Any]:
    """Self time per component and category, averaged per generation, in seconds."""
    hooks = [
        *_scope(model.text_encoder, "text_encoder"),
        *_scope(model.unet, "denoiser"),
        *_scope(model.vae.decoder, "vae_decoder"),
    ]
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            for _ in range(repeats):
                model.generate()
    finally:
        for hook in hooks:
            hook.remove()

    groups: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    ops: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "self_s": 0.0})
    for event in prof.events() or []:
        seconds = event.self_cpu_time_total / 1e6 / repeats
        scope = event.name.startswith(_SCOPE)
        kind = "framework" if scope else operators.category(event.name)
        groups[_component(event)][kind] += seconds
        if not scope:
            ops[event.name]["calls"] += 1 / repeats
            ops[event.name]["self_s"] += seconds
    top = sorted(ops.items(), key=lambda kv: -kv[1]["self_s"])[:40]
    return {
        "repeats": repeats,
        "self_s": {c: dict(sorted(k.items(), key=lambda kv: -kv[1])) for c, k in groups.items()},
        "operators": dict(top),
    }
