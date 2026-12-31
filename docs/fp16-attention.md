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
