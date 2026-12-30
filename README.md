# ARM-VisionLab

Reproducible benchmarking of text-to-image diffusion models on Arm CPUs, built to answer one question: **can operator-level characterisation predict which optimisations will help, and do those choices carry over between Arm CPU designs?**

> **Status: Stage 2 of 8, characterisation.** There are no benchmark results yet. The tools run on Arm, and [early findings](docs/stage-2-findings.md) are labelled exploratory.

## What works today

- Text-to-image latent diffusion, timed by component: text encoder, denoiser, scheduler and VAE decoder
- Arithmetic and data per operator, counted without running a model (`avl count`)
- Time per operator, from a separate profiled run (`avl profile`)
- Thread sweeps (`avl run ... --threads 1 2 4 8`)
- FP32 and BF16 on the CPU with PyTorch
- Every replicate in a fresh process, with configurations interleaved in random order
- Medians with 95% intervals from a two-level bootstrap
- A record of CPU features, power state, software versions, git commit and every raw timing
- An evidence label on every record, so test runs cannot be mistaken for results

Quantisation, ONNX Runtime, ExecuTorch, hardware counters and image-quality metrics are planned, not implemented.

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

The first run downloads several gigabytes, and the download is not part of the timings. This path has not yet been run against the real model.

## Evidence labels

| Label | Meaning | Usable as a result |
| --- | --- | --- |
| `measurement` | Real model, Arm CPU, committed code | Yes |
| `uncommitted-code` | The commit does not describe what ran | No |
| `ci-smoke` | Trained model on a shared automated-test runner | No |
| `not-arm` | Any other architecture | No |
| `random-weights` | Weights are not a trained model | No |

Each record also carries a `platform_class`: `apple-silicon` or `arm-linux`. The two are never pooled, and `avl compare` refuses speedups across machines.

## Layout

```text
configs/             experiment definitions
src/armvisionlab/
  config.py          strict configuration
  hardware.py        CPU, features and power state
  environment.py     versions, build and git commit
  memory.py          peak memory
  counting.py        arithmetic and data per operator
  profiling.py       time per operator
  operators.py       operator categories
  workloads/         models under test
  worker.py          one process replicate
  runner.py          ordering, isolation and storage
  stats.py           two-level bootstrap
  report.py          summaries and comparisons
docs/                methodology, GitHub setup and experiment log
results/raw/         local scratch output, not committed
results/exploratory/ records behind early findings, not results
results/published/   raw records behind reported numbers, once there are any
scripts/             figures
```

## Documentation

- [Methodology](docs/methodology.md): what is measured, and why it is done this way
- [Stage 2 findings](docs/stage-2-findings.md): what the counts and a first Arm profile show
- [GitHub setup](docs/github-setup.md): publish this repository safely
- [Experiment log](docs/experiment-log.md): what was run, decided and learned

## Licence

Code is under the [Apache License 2.0](LICENSE). Model weights are not included and keep their own licences. Read each model card before use.

The code and documentation so far were drafted with AI assistance (Claude).
