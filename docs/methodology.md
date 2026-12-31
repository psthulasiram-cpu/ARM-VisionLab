# Methodology

## The ideas you need

**Warm-up.** The first run is slower: memory pages are touched for the first time and kernels are set up. It is timed and stored separately, not mixed in.

**Replication.** Repeats inside one process share a memory layout and thread placement, so they agree with each other more than they should. Starting a new process gives an independent look. In the same way, processes in one session share a machine and a time of day. `tests/test_stats.py` demonstrates the consequence: on simulated data, treating repeats or sessions as independent gives 95% intervals that miss the truth far more than 5% of the time.

**Bootstrap over levels.** To get an interval, the code resamples sessions, then processes within each session, then repeats within each process, and recomputes the median 5,000 times. The middle 95% of those medians is the interval. The summary warns when there are fewer than five processes, or two to four sessions. With a single session, the interval describes only that machine on that occasion.

**Comparisons inside a session.** `avl compare` takes the ratio within each session and then the median over sessions, so a slow machine or a warm day affects both sides equally. It refuses two versions that were never measured in the same session.

**Randomised blocks.** Running all of A and then all of B lets a warming laptop make B look slow. Each block instead runs every configuration once, in a new order.

**Amdahl's law.** If a part takes a fraction `f` of the time and becomes `s` times faster, the whole becomes `1 / ((1 - f) + f / s)` times faster. Doubling the speed of a part that takes 40% gives only 1.25x. This is why timings are split by component.

## What is timed

The clock starts with prompt tokens ready and noise generated. It stops when the VAE decoder returns the image. Loading, tokenising, saving and hashing are outside it. `components_s` excludes a little loop overhead, so the parts sum to slightly less than `total_s`.

With guidance on, each step runs the denoiser on a batch of two. Turning guidance off roughly halves the work, so runs with and without it are different workloads.

`images_per_s` is batch size divided by median latency. It is not a separate measurement.

## Compiled runs

With the `executorch` backend only the denoiser is compiled, as in Arm's published models. The text encoder and VAE decoder stay in PyTorch and FP32. A program is built once, in a process of its own, before anything is timed. Its file name contains a hash of everything that changes it, so a stale program cannot be reused by mistake.

With guidance on, the program runs once per branch (with and without the prompt) and not on a batch of two. That is also what Arm's files do. It halves the largest buffers, which are the attention matrices.

`softmax_guard` says whether attention is exported as PyTorch defines it, with a check for fully masked rows, or with an ordinary softmax. [The INT8 puzzle](int8-puzzle.md) explains why that matters.

XNNPACK reports 1x1 convolutions as fully connected layers. So compare its convolution and linear layers together, not separately, with operator counts.

## Weights and memory layout

A checkpoint can carry more than numbers. The published Tiny-SD weights are pickle files that keep a channels-last layout for the 1x1 convolutions, which `is_contiguous()` does not reveal. PyTorch then changes layout in the middle of the model, and so changes the kernels it uses. All weights are therefore put into the default layout when they are loaded.

## Ceilings

`avl ceilings` measures the most arithmetic the CPU can do per instruction type (FP32, FP16, BF16 and INT8), and its memory bandwidth. A kernel's speed next to the ceiling shows how much of the hardware the software uses. It needs a C compiler.

## Comparing images

In FP32, two mathematically equal versions of a model give nearly equal images. In INT8 they may not. Dynamic INT8 finds its scales at run time, so a difference the size of a rounding error can shift the scale of a whole tensor. Steps and guidance then magnify it.

So a difference between two INT8 images means nothing until it is compared with a control: the same program run with `--nudge 1e-6`, which scales the starting noise by one part in a million.

A better test for INT8 is `avl error`. It records the inputs that a reference denoiser saw while making an image, gives the same inputs to every other version, and compares single outputs as a signal-to-noise ratio. Errors cannot feed into the next step, so the numbers are repeatable.

## Judging image quality

"Did the picture change?" and "is the picture worse?" are different questions. PSNR and LPIPS answer only the first. For the second, `avl gallery` makes one image per prompt and `avl score` judges each against its prompt, with PickScore (trained on people's choices) and CLIP score. The scoring models are pinned to a commit like any other model.

Prompts differ far more than versions do. So every version makes the same prompts from the same starting noise, scores are compared prompt by prompt, and `stats.mean_difference` resamples prompts.

A score is a model's opinion. Before trusting it, check that it sees damage you made on purpose, and look at the pictures.

## Memory

| Field | Meaning |
| --- | --- |
| `peak_rss_process_bytes` | Peak for the whole process, including model loading. Use this across platforms |
| `peak_rss_inference_bytes` | Peak after loading. Linux only; `null` on macOS |

On Linux the code reads `VmHWM`, not `getrusage().ru_maxrss`, because the latter can be inherited from the parent process. macOS compresses memory under pressure, so close other applications.

## Checks on every run

- The image must contain no NaN or infinity, or the run fails.
- The same configuration must give the same image hash on one machine. BF16 and FP32 images will differ from each other.
- Rising latency within a process raises a throttling warning.

## Known limits

- `hardware.id` identifies a type of machine, not one machine: equal cloud machines share it. `run_id` tells sessions apart.
- GitHub's Arm runners are sometimes a Neoverse N2 and sometimes a V3, and the type cannot be chosen. Check the CPU on every record.
- macOS has no supported way to pin threads to performance cores.
- Speedup intervals resample each configuration separately and ignore block pairing. That usually makes them wider, not narrower.
- On Linux, the locked PyTorch package is the general build and includes CUDA libraries. The CPU still does the work. Before the Graviton stage, test the CPU-only build and record which one is used, since their matrix libraries may differ.
- Energy is not measured.
