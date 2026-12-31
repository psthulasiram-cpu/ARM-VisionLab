"""One process. Started by the runner; reads a job on stdin, prints JSON."""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import config, memory


def _model(exp: config.Experiment) -> Any:
    import torch

    torch.set_num_threads(exp.runtime.threads)

    from .workloads.latent_diffusion import LatentDiffusion

    return LatentDiffusion(exp)


def measure(exp: config.Experiment) -> dict[str, Any]:
    import torch

    from .workloads.latent_diffusion import image_digest

    t0 = time.perf_counter()
    model = _model(exp)
    load_s = time.perf_counter() - t0
    peak_load = memory.peak_rss_bytes()
    resettable = memory.reset_peak()

    warmup = [model.generate().total_s for _ in range(exp.protocol.warmup)]
    runs = []
    for _ in range(exp.protocol.repeats):
        g = model.generate()
        finite = bool(torch.isfinite(g.image).all())
        runs.append(
            {
                "total_s": g.total_s,
                "components_s": g.components_s,
                "step_s": g.step_s,
                "image_sha256": image_digest(g.image) if finite else None,
                "finite": finite,
            }
        )
    peak_after = memory.peak_rss_bytes()
    return {
        "load_s": load_s,
        "warmup_total_s": warmup,
        "runs": runs,
        "peak_rss_process_bytes": max(peak_load, peak_after),
        "peak_rss_inference_bytes": peak_after if resettable else None,
        "parameter_bytes": model.parameter_bytes(),
        "threads_effective": torch.get_num_threads(),
    }


def profile(exp: config.Experiment) -> dict[str, Any]:
    if exp.runtime.backend == "executorch":
        from . import executorch_backend

        return executorch_backend.profile(exp)

    from . import profiling

    model = _model(exp)
    for _ in range(exp.protocol.warmup):
        model.generate()
    plain = [model.generate().total_s for _ in range(exp.protocol.repeats)]
    return {"unprofiled_total_s": plain, **profiling.profile(model, exp.protocol.repeats)}


def compile_denoiser(exp: config.Experiment) -> dict[str, Any]:
    from . import executorch_backend

    return executorch_backend.compile_denoiser(exp)


def generate(exp: config.Experiment, image: str, nudge: float) -> dict[str, Any]:
    from .workloads.latent_diffusion import image_digest, save_image

    g = _model(exp).generate(nudge)
    save_image(g.image, Path(image))
    return {
        "image_sha256": image_digest(g.image),
        "nudge": nudge,
        "total_s": g.total_s,
        "components_s": g.components_s,
    }


def gallery(
    exp: config.Experiment, prompts: list[tuple[int, str]], folder: str, nudge: float
) -> dict[str, Any]:
    import torch

    from .workloads.latent_diffusion import image_digest, save_image

    model = _model(exp)
    images = []
    for number, prompt in prompts:
        model.use(prompt, seed=number)
        g = model.generate(nudge)
        if not torch.isfinite(g.image).all():
            raise ValueError(f"image {number} contains NaN or infinity")
        save_image(g.image, Path(folder) / f"{number}.png")
        digest = image_digest(g.image)
        images.append(
            {"id": number, "prompt": prompt, "image_sha256": digest, "total_s": g.total_s}
        )
    return {"nudge": nudge, "images": images}


def error(exp: config.Experiment, candidates: list[dict[str, Any]], every: int) -> dict[str, Any]:
    import torch

    from . import fidelity

    torch.set_num_threads(exp.runtime.threads)
    return fidelity.compare(exp, [config.from_dict(c) for c in candidates], every)


JOBS: dict[str, Callable[..., dict[str, Any]]] = {
    "measure": measure,
    "profile": profile,
    "compile": compile_denoiser,
    "generate": generate,
    "gallery": gallery,
    "error": error,
}


def main() -> None:
    # Compiled libraries print to the process's standard output directly, past `sys.stdout`.
    # Keep the real output for the result, and send everything else to standard error.
    with os.fdopen(os.dup(1), "w") as out:
        os.dup2(2, 1)
        job = json.load(sys.stdin)
        options = job.get("options", {})
        result = JOBS[job["job"]](config.from_dict(job["config"]), **options)
        json.dump(result, out)


if __name__ == "__main__":
    main()
