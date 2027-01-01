# ARM-VisionLab

[![CI](https://github.com/psthulasiram-cpu/ARM-VisionLab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/psthulasiram-cpu/ARM-VisionLab/actions/workflows/ci.yml)

Reproducible benchmarking of text-to-image diffusion models on Arm CPUs, built to answer one question: **can operator-level characterisation predict which optimisations will help, and do those choices carry over between Arm CPU designs?**

> **Status: Stage 4 of 8.** Image scores are results. Timings so far come from shared cloud machines and are labelled exploratory. Controlled runs on an M3 Max and an Arm server come next.

## First finding: a faster recipe for image generation on an Arm CPU

Arm publishes an INT8 version of the Tiny-SD image generator, made for a phone. On a Neoverse N2 server CPU, three changes cut the time for one image from 202 s to 88 s:

1. **Remove a check around softmax** that this model never needs. It took 37% of the INT8 denoiser's time.
2. **Run attention in FP16.** Arm's recipe leaves it in FP32, where it took another 31%.
3. **Run the image decoder in BF16.** Arm's recipe leaves it in FP32 too.

![Time per call, speedup by image size, time per image and error per call](docs/figures/fp16-attention.png)

The first two changes and the final mix were predicted, and the predictions committed, before they were measured. Timings came within about 5% for the first change and 2.5% for the rest.

**The pictures hold up.** Over 240 prompts, the faster version scores as high as the original in FP32, and a little higher than PyTorch in BF16 given the same time. With 16 steps it takes 61 s and still matches the original, which takes 309 s.

![Image quality against time](docs/figures/image-quality.png)

**Limits.** Shared cloud machines and one small model. Quality is judged by a model of people's preferences (PickScore), not by people. The softmax overhead was already known: [ExecuTorch #25043](https://github.com/pytorch/executorch/pull/25043) removes it. Why the same INT8 recipe gains so little on the phone is still open.

Whether to spend a time budget on more INT8 steps or fewer precise ones was asked before, with modelled GPU time, by [Sanyal and Chinchali (2026)](https://doi.org/10.48550/arXiv.2612.02199). Here the time is measured, on an Arm CPU.

Plans, predictions, results and mistakes: [the INT8 puzzle](docs/int8-puzzle.md), [attention in FP16](docs/fp16-attention.md) and [image quality](docs/image-quality.md).

## What works today

- Text-to-image latent diffusion, timed by component: text encoder, denoiser, scheduler and VAE decoder
- Arithmetic and data per operator, counted without running a model (`avl count`)
- Time per operator, from a separate profiled run (`avl profile`)
- Thread sweeps (`avl run ... --threads 1 2 4 8`)
- FP32 and BF16 on the CPU with PyTorch
- FP32 and dynamic INT8 denoisers compiled with ExecuTorch and XNNPACK, optionally with attention in FP16, and a list of the operators XNNPACK leaves out
- Single-call error of a faster denoiser on the reference's own inputs (`avl error`)
- Peak arithmetic and memory rates of the CPU, to judge kernels against (`avl ceilings`)
- Single images with a sensitivity control (`avl generate`)
- One image per prompt for many prompts, judged by PickScore, CLIP score and LPIPS (`avl gallery`, `avl score`)
- Every replicate in a fresh process, with configurations interleaved in random order
- Medians with 95% intervals that resample sessions, then processes, then repeats
- A record of CPU features, power state, software versions, git commit and every raw timing
- An evidence label on every record, so test runs cannot be mistaken for results

ONNX Runtime, static quantisation and hardware counters are planned, not implemented.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and either an Apple Silicon Mac on macOS 14 or later, or 64-bit Linux.

```bash
uv sync
uv run pytest
uv run avl hardware
uv run avl run configs/smoke-fp32.yaml configs/smoke-bf16.yaml
uv run avl summarise results/raw/*.jsonl
```

The smoke configurations use random weights and download nothing. Their timings are meaningless.

ExecuTorch is optional: install it with `uv sync --group backends`. `avl ceilings` needs a C compiler.

## Repeat the finding

```bash
uv sync --group backends
scripts/fp16_attention.sh timing 2
uv run avl summarise results/raw/fp16-attention/*.jsonl
```

This times all eight versions of Tiny-SD in random order, with a new process for each of five repeats, and then profiles them. The `2` is the thread count. It took about an hour on a 4-core cloud machine, plus a download of about 2 GB the first time.

## Measure a real model

```bash
cp configs/sd15-fp32.template.yaml configs/sd15-fp32.yaml
uv run avl resolve-revision stable-diffusion-v1-5/stable-diffusion-v1-5
```

Paste the printed commit into `revision`, set `threads` to your performance-core count, and commit the file. Then:

```bash
uv run avl validate configs/sd15-fp32.yaml
uv run avl run configs/sd15-fp32.yaml
```

The first run downloads several gigabytes, and the download is not part of the timings. This path has been run with Tiny-SD on Arm Linux, but not yet with Stable Diffusion 1.5.

## Evidence labels

| Label | Meaning | Usable as a result |
| --- | --- | --- |
| `measurement` | Real model, Arm CPU, committed code. Image scores from test runners count, because load cannot change an image | Yes |
| `uncommitted-code` | The commit does not describe what ran | No |
| `ci-smoke` | Timings of a trained model on a shared automated-test runner | No |
| `not-arm` | Any other architecture | No |
| `random-weights` | Weights are not a trained model | No |

Each record also carries a `platform_class`: `apple-silicon` or `arm-linux`. The two are never pooled, and `avl compare` refuses speedups across machines or sessions.

## Layout

```text
configs/             experiment definitions
prompts/             captions for judging image quality
src/armvisionlab/
  config.py          strict configuration
  hardware.py        CPU, features and power state
  environment.py     versions, build and git commit
  memory.py          peak memory
  counting.py        arithmetic and data per operator
  profiling.py       time per operator
  executorch_backend.py  compile, run and profile the denoiser with ExecuTorch
  fidelity.py        single-call error against a reference
  quality.py         scores of images against their prompts and against each other
  ceilings.py        peak arithmetic and memory rates (C source in native/)
  operators.py       operator categories
  workloads/         models under test
  worker.py          one process replicate
  runner.py          ordering, isolation and storage
  stats.py           medians and bootstrap intervals over nested levels
  report.py          summaries and comparisons
docs/                methodology, GitHub setup and experiment log
results/raw/         local scratch output, not committed
results/exploratory/ records behind early findings, not results
results/published/   raw records behind reported numbers
scripts/             experiments and figures
```

## Documentation

- [Methodology](docs/methodology.md): what is measured, and why it is done this way
- [The INT8 puzzle](docs/int8-puzzle.md): where INT8's gain goes, with predictions made in advance
- [Attention in FP16](docs/fp16-attention.md): a faster INT8 version, and a first look at a second Arm CPU
- [Image quality](docs/image-quality.md): whether the faster pictures are as good, and whether INT8 beats taking fewer steps
- [Stage 2 findings](docs/stage-2-findings.md): what the counts and a first Arm profile show
- [GitHub setup](docs/github-setup.md): publish this repository safely
- [Experiment log](docs/experiment-log.md): what was run, decided and learned

## AI assistance

This project is built with an AI assistant (Claude). It helped with the plan, code, experiments, analysis and documentation.

## Licence

Code is under the [Apache License 2.0](LICENSE). Model weights are not included and keep their own licences. Read each model card before use.
