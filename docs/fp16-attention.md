# Attention in FP16 inside an INT8 denoiser

[The INT8 puzzle](int8-puzzle.md) ended with attention as the largest cost left. With the softmax guard gone, attention took 49% of the INT8 denoiser's time on a Neoverse N2, because Arm's INT8 recipe leaves it in FP32. This page tests one remedy: run attention, and only attention, in FP16.

**Everything down to "How to run it" was committed before the experiment ran.** Results are added below it.

## Why FP16, and what could go wrong

FP16 numbers are half the size, so one instruction handles twice as many. On this CPU the measured peak for FP16 is 2.0 times the FP32 peak. The CPU has still faster instructions for INT8 and BF16. FP16 comes first because it only changes the number format: there are no scales to choose, and ExecuTorch already accepts it.

The risk is accuracy. In a 512x512 image, each attention output is a sum of up to 4,096 products, and FP16 rounds after every addition. A trial at full size with random weights gave a signal-to-noise ratio of 45 dB per call. INT8's own error is about 29 dB, which is far larger. So FP16 should be harmless inside an INT8 denoiser, even though it is not exact.

## What is compared

All versions use the same Tiny-SD weights as before.

| Version | Layers | Attention | Text encoder and decoder |
| --- | --- | --- | --- |
| `executorch-int8-guard`: Arm's recipe | INT8 | FP32 with the guard | FP32 |
| `executorch-int8-plain` | INT8 | FP32 | FP32 |
| `executorch-int8-fp16-attention` | INT8 | FP16 | FP32 |
| `executorch-int8-fp16-attention-bf16-rest`: the mix | INT8 | FP16 | BF16, in PyTorch |
| `pytorch-bf16`: the version to beat | BF16 | BF16 | BF16 |
| `executorch-fp32-fp16-attention`: accuracy only | FP32 | FP16 | FP32 |

One more change applies to every version without a guard. The scale factor now goes on the queries and not on the much larger score matrix, as in the version with a guard. The earlier page's `executorch-int8-plain` spent 53 ms per call on that multiplication.

- **Speed:** 512x512, four unguided steps, five processes per version in random order, two threads.
- **Where the time goes:** profiled calls at one, two and four threads.
- **Image size:** profiled calls at 256, 384, 512 and 768 pixels.
- **Accuracy per call:** every version gets the exact inputs that the FP32 denoiser saw while making an image, and single outputs are compared. This avoids the problem that INT8 images drift for no real reason. Four prompts, five of 25 guided steps each. The predictions below are about one guidance branch at a time. Mixing the two branches with a guidance scale of 7.5 magnifies every error, for every version, and that figure is reported too.
- **Images:** 25 guided steps for the same four prompts, with the nudge control from the earlier page.

## Predictions

They come from `scripts/fp16_attention_predict.py`. No FP16 kernel has been timed on this CPU, so this is a harder test than last time. The assumption is that FP16 matrix products and softmax reach the same share of the FP16 peak as the FP32 ones reach of theirs. Conversions between FP32 and FP16 are assumed to cost nothing.

| Seconds per denoiser call, two threads | 256x256 | 384x384 | 512x512 | 768x768 |
| --- | --- | --- | --- | --- |
| INT8, attention in FP32 | 0.33 | 0.91 | 2.06 | 7.45 |
| INT8, attention in FP16 | 0.29 | 0.74 | 1.54 | 4.87 |
| **Speedup from FP16 attention** | **1.12x** | **1.22x** | **1.34x** | **1.53x** |

1. **Speed:** the times above. The 768x768 column lies outside the sizes measured so far.
2. **Whole image at Arm's settings:** 105 s with FP16 attention and 88 s for the mix. BF16 in PyTorch took 110 s and Arm's recipe 202 s.
3. **Four-step image:** 17.2 s for the mix, against 20.2 s for BF16 in PyTorch.
4. **Accuracy of FP16 attention alone:** at least 40 dB per call in an FP32 denoiser.
5. **Accuracy inside the INT8 denoiser:** the error per call grows by less than 1 dB.

A time counts as wrong if it is more than 15% out, or 25% at sizes other than 512x512.

**Decision rule.** FP16 attention is worth adopting if it makes the INT8 call at least 20% faster at 512x512 and prediction 5 holds. The mix is the fastest version if its four-step time beats BF16 in PyTorch and the 95% interval of the ratio excludes 1.

### One addition to this plan

GitHub assigned two kinds of CPU to the first run on 31 December 2026. The size sweep and prompts 1 and 2 ran on a Neoverse N2, but the repeated timings and prompts 3 and 4 ran on a Neoverse V3. The predictions are for the N2. So the repeated timings are run again: four jobs, each on whichever CPU it gets, with all versions from both pages and with `avl ceilings`. Nothing is pooled across CPU types. All four got an N2, so a third run made twelve short attempts to get a V3, each stopping at once on any other CPU.

The V3 was no faster than the N2 in that first run, although it is Arm's larger design. The second run therefore tests a guess, written down here first: **the V3's measured peak is at least 1.5 times the N2's, and the kernels use a much smaller share of it.** If the peaks are equal instead, the limit is the virtual machine and not the software.

## What it cannot show

- Anything about phones or Apple Silicon. The CPUs are in shared cloud machines, so the records are labelled `ci-smoke` and stay exploratory.
- Whether INT8 images are good enough. Four prompts can show drift between versions, not quality.

## How to run it

```bash
uv sync --group backends
scripts/fp16_attention.sh timing 2
scripts/fp16_attention.sh sizes 2
scripts/fp16_attention.sh prompt-1 2   # and prompt-2, prompt-3, prompt-4
```

The last number is the thread count.

## Results

Run on 31 December 2026 on GitHub's Arm runners. The size sweep, the prompts and the V3 timings are from commit `f1afd82`, the N2 timings on four machines from `3607dff`, and the V3 ceilings from `2352f60`. **These results are exploratory:** shared cloud machines, one small model and four prompts.

**FP16 attention is worth adopting.** It makes the INT8 denoiser 1.32 times faster at 512x512, with 1.31 to 1.32 on each of four machines, and adds at most 0.7 dB to its error per call.

**The mix is the fastest version of Tiny-SD measured here.** With INT8 layers, FP16 attention and a BF16 decoder, an image at Arm's settings takes 87 to 89 s on the N2. PyTorch in BF16 took 112 to 115 s, and Arm's INT8 recipe 202 s. Arm published that recipe for a phone, not for this CPU.

![Time per call, speedup by image size, time per image and error per call](figures/fp16-attention.png)

Neoverse N2, two threads. Times are medians over four machines, except in the size sweep, which has one profiled call per point. In the accuracy panel each dot is one call, with four prompts and five steps, and the ticks are medians.

### Time and memory

| Version | One denoiser call (s) | Four-step image (s) | Image at Arm's settings (s) | Peak memory (GB) |
| --- | --- | --- | --- | --- |
| INT8, Arm's recipe | 3.51 [3.48, 3.55] | 42.1 [41.8, 42.7] | 202, earlier run | 5.6 |
| INT8, guard removed | 2.05 [2.04, 2.08] | 36.4 [36.0, 36.7] | 129, 130 | 4.0 |
| INT8, FP16 attention | 1.56 [1.54, 1.58] | 34.3 [34.0, 34.7] | 104, 107 | 3.7 |
| The mix | 1.55 [1.54, 1.58] | 17.4 [17.2, 18.0] | 87, 89 | 4.0 |
| PyTorch BF16 | 2.05 [2.03, 2.15] | 19.4 [19.3, 20.4] | 112, 115 | 4.0 |

Neoverse N2, two threads, 512x512. The first two columns are medians over four machines of each machine's median over five processes. The 95% intervals resample machines, then processes. Four machines are few: in simulations with the spread seen here, such intervals contained the truth 86% to 96% of the time. "Arm's settings" means 25 guided steps, timed once for each of prompts 1 and 2.

### Did the predictions hold?

1. **Speed: yes.** All eight calls in the size sweep were within 2.5%, including 768x768.
2. **Whole image: yes.** 104 and 107 s against 105 s, and 87 and 89 s against 88 s.
3. **Four-step image: yes.** 17.4 s against 17.2 s.
4. **FP16 attention alone: only partly.** Its error had a median of 43.8 dB, but 8 of 40 outputs fell below the 40 dB predicted, the lowest at 34 dB. All eight came from the last step, where every version is least accurate.
5. **FP16 attention inside INT8: yes.** The error grew by 0.3 dB on average and by 0.7 dB at most, over 40 outputs.

Across all 19 N2 timings the median error was 1.1% and the largest 2.5%. The assumption behind them was nearly right: the FP16 matrix products reached 84% of their peak, against 90% in FP32, and softmax gained a little more than twice its speed.

Both parts of the decision rule are met. The mix makes a four-step image 1.12 times faster than PyTorch in BF16, with a 95% interval from 1.11 to 1.13. The ratio is taken on each machine, so differences between machines cancel.

### A second CPU: Neoverse V3

**The same choice wins on both.** On the V3 the versions finish in the same order: the mix 17.7 s for a four-step image, PyTorch BF16 19.1 s, FP16 attention 33.9 s, guard removed 35.9 s and Arm's recipe 41.2 s. So for this pair of CPUs, hypothesis H4 (the best choice does not carry over) is rejected.

**The guess written down above was wrong.** The V3's measured peak was 6% below the N2's for every instruction type, for example 102 against 108 GFLOP/s in FP32 with two threads. Its memory was 20% to 30% faster with two threads. The kernels reach about the same share of the peak on both, so they are not what holds the V3 back.

What does hold it back is open. Arm's optimisation guides give the [V3](https://documentation-service.arm.com/static/6734eb2627eda361ad4da4f4) four vector pipelines and the [N2](https://documentation-service.arm.com/static/63907c412b0dd145f8030d45) two. The measured peak would fit four pipelines at 1.6 GHz, or two at 3.2 GHz, and this test cannot tell which. The ceilings come from a single V3 machine.

### The pictures

![Four prompts in four versions](figures/fp16-attention-images.jpg)

All of them are plausible. The control passes for every prompt: moving INT8's attention from FP32 to FP16 changed the pictures no more than the nudge did, within 2 dB.

BF16 does not always stay close to FP32. It does for three prompts (35 to 41 dB), but the fruit bowl comes out visibly different (19 dB). The earlier page had only the first prompt and said more than one prompt can show.

### Next

1. Repeat this on the M3 Max, a very different Arm design.
2. Find out what limits the V3, by measuring its clock beside its peak.
3. Speed up the decoder. Even in BF16 it is 64% of a four-step image.
4. Score image quality over many prompts. **Done:** see [image quality](image-quality.md).

### Records

In `results/exploratory/fp16-attention/`: `predictions.json`, `timings.jsonl`, `profiles.jsonl`, `ceilings.jsonl`, `images.jsonl` and `errors.jsonl`. Every record names its CPU. To rebuild the table, the comparison with BF16 and the figure:

```bash
R=results/exploratory/fp16-attention
uv run avl summarise $R/timings.jsonl --cpu "Neoverse N2"
uv run avl compare $R/timings.jsonl --cpu "Neoverse N2" \
  --baseline pytorch-bf16 --candidate executorch-int8-fp16-attention-bf16-rest
uv run --group plots scripts/plot_fp16_attention.py $R figure.png
```
