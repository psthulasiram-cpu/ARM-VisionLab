# Stage 2: early findings

Two kinds of evidence appear here, and they are not equal.

- **Counts** come from the architecture alone. They are exact under the rules in `counting.py` and do not depend on any machine.
- **Times** come from one profiled run on a shared two-core cloud runner, with random weights. They are exploratory and must not be quoted as results.

![Work versus time in Stable Diffusion 1.5](figures/sd15-work-versus-time.png)

Setup: Stable Diffusion 1.5 architecture, 512x512, FP32. Time: PyTorch 2.16.0, two threads, Neoverse N2, two guided steps, one repeat after a warm-up.

## What the counts show

| One call of | Arithmetic | Data read and written |
| --- | --- | --- |
| Text encoder (prompt and empty prompt) | 27 GFLOP | 0.7 GB |
| Denoiser, one guided step | 1,607 GFLOP | 14.2 GB |
| VAE decoder | 2,515 GFLOP | 16.8 GB |

- **Decoding costs as much arithmetic as 1.6 guided steps**, or 3.1 unguided ones. At 4 unguided steps the VAE decoder is 44% of all arithmetic; at 20 it is 13%.
- **Operators with no matrix arithmetic handle much of the data:** 47% in the denoiser and 70% in the decoder. These are normalisation, activation, additions and copies.
- **Some work does nothing.** Diffusers divides by a scale factor that is 1.0 in this model. Those divisions are 4% of the denoiser's data and 9% of the decoder's. A graph optimiser may remove them.

## What the exploratory profile suggests

- **Time followed arithmetic, not data.** Non-matrix operators took 3% of the denoiser's time and 6% of the decoder's. That is what a compute-limited workload looks like on two cores in FP32.
- **Scaling the measured times to 4 unguided steps** puts the decoder at 43% of the time, against 44% from arithmetic alone.
- **Attention ran slower per operation** than convolution and linear layers: about 67 against 92 to 96 GFLOP/s in the denoiser.

## What this does to the hypotheses

- **H1** (the decoder becomes a main bottleneck in few-step generation) now looks likely from arithmetic alone. It needs confirming, but it is no longer a bold prediction.
- **H2** (operators left in floating point cap the gain from INT8): this page first said that H2 looked weaker, because only 3% to 6% of time was outside matrix kernels. **That reasoning was wrong, and Stage 3 corrects it.** It counted attention as work that INT8 speeds up, but Arm's INT8 recipe leaves attention in FP32. It also assumed that ExecuTorch spends its time as PyTorch does, and it does not. See [the INT8 puzzle](int8-puzzle.md).

## Two traps found on the way

- **The runner's CPU changes between runs.** It reported Neoverse V3 once and Neoverse N2 once.
- **PyTorch from PyPI on Arm Linux is a CUDA build that uses NVIDIA's NVPL for matrix routines.** It is not known here whether the CPU-only build is faster or slower. Test both before fixing the baseline.

## Reproduce

```bash
uv run avl count configs/sd15-architecture.yaml > counts.json
uv run avl profile configs/sd15-architecture.yaml > profile.json
uv run --group plots scripts/plot_work_versus_time.py counts.json profile.json figure.png
```

The records behind this page are in `results/exploratory/`.
