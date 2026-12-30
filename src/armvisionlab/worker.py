"""One process. Started by the runner; reads a job on stdin, prints JSON."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from . import config, memory


def measure(exp: config.Experiment) -> dict[str, Any]:
    import torch

    torch.set_num_threads(exp.runtime.threads)

    from .workloads.latent_diffusion import LatentDiffusion, image_digest

    t0 = time.perf_counter()
    model = LatentDiffusion(exp.workload, exp.runtime.dtype, exp.seed)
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
    import torch

    torch.set_num_threads(exp.runtime.threads)

    from .profiling import profile as run_profile
    from .workloads.latent_diffusion import LatentDiffusion

    model = LatentDiffusion(exp.workload, exp.runtime.dtype, exp.seed)
    for _ in range(exp.protocol.warmup):
        model.generate()
    plain = [model.generate().total_s for _ in range(exp.protocol.repeats)]
    return {"unprofiled_total_s": plain, **run_profile(model, exp.protocol.repeats)}


JOBS = {"measure": measure, "profile": profile}


def main() -> None:
    # Libraries may print to stdout; keep it for the result alone.
    out, sys.stdout = sys.stdout, sys.stderr
    job = json.load(sys.stdin)
    result = JOBS[job["job"]](config.from_dict(job["config"]))
    json.dump(result, out)


if __name__ == "__main__":
    main()
