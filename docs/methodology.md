# Methodology

## The ideas you need

**Warm-up.** The first run is slower: memory pages are touched for the first time and kernels are set up. It is timed and stored separately, not mixed in.

**Replication.** Repeats inside one process share a memory layout and thread placement, so they agree with each other more than they should. Starting a new process gives an independent look. `tests/test_stats.py` demonstrates the consequence: on simulated data, treating repeats as independent gives 95% intervals that miss the truth far more than 5% of the time.

**Two-level bootstrap.** To get an interval, the code resamples processes, then repeats within each one, and recomputes the median 5,000 times. The middle 95% of those medians is the interval. Below five processes the summary warns that the interval is not trustworthy.

**Randomised blocks.** Running all of A and then all of B lets a warming laptop make B look slow. Each block instead runs every configuration once, in a new order.

**Amdahl's law.** If a part takes a fraction `f` of the time and becomes `s` times faster, the whole becomes `1 / ((1 - f) + f / s)` times faster. Doubling the speed of a part that takes 40% gives only 1.25x. This is why timings are split by component.

## What is timed

The clock starts with prompt tokens ready and noise generated. It stops when the VAE decoder returns the image. Loading, tokenising, saving and hashing are outside it. `components_s` excludes a little loop overhead, so the parts sum to slightly less than `total_s`.

With guidance on, each step runs the denoiser on a batch of two. Turning guidance off roughly halves the work, so runs with and without it are different workloads.

`images_per_s` is batch size divided by median latency. It is not a separate measurement.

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

- macOS has no supported way to pin threads to performance cores.
- Speedup intervals resample each configuration separately and ignore block pairing. That usually makes them wider, not narrower.
- On Linux, the locked PyTorch package is the general build and includes CUDA libraries. The CPU still does the work. Before the Graviton stage, test the CPU-only build and record which one is used, since their matrix libraries may differ.
- Energy is not measured.
