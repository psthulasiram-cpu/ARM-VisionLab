# The INT8 puzzle

Arm publishes a small image generator, Tiny-SD, in FP32 and INT8. On a phone its INT8 version is only 1.17 times faster ([model card](https://huggingface.co/Arm/tiny-sd-int8-xnnpack-executorch-vivo-x300)). Arm's INT8 image classifier ViT-B/16, on the same phone, is 2.87 times faster than its baseline ([evaluation](https://developer.arm.com/ai/models/hugging-face/Arm/vit-b-16-int8-xnnpack-executorch-vivo-x300/vit-b16-int8-pte)). Where does the time go in image generation?

**Everything down to "How to run it" was committed before the experiment ran.** Results are added below it.

## The suspected cause

An earlier profile of Arm's files on a Neoverse N2 server CPU put 38% of the INT8 denoiser's time in five small operators around softmax: `eq`, `logical_not`, `any`, `full_like` and `where`. PyTorch adds them so that an attention row with everything masked gives zeros and not NaN. Tiny-SD masks nothing, so they never change its output. XNNPACK does not take them, so they run in slower general kernels, on every element of every attention matrix.

This page calls that group the **softmax guard**.

The overhead is already known. ExecuTorch pull request [#25043](https://github.com/pytorch/executorch/pull/25043) removes it for XNNPACK; on 31 December 2026 it was not in the main branch. Arm's separate accelerator backend has a pass that does the same. The open question here is what the guard costs in image generation, where the attention matrices are far larger than in a classifier, and how it changes what INT8 seems to be worth.

## What is compared

Six versions of the same Tiny-SD weights. Only the denoiser differs.

| Version | Denoiser runs in | Precision | Softmax guard |
| --- | --- | --- | --- |
| `pytorch-fp32` | PyTorch | FP32 | none: one fused attention kernel |
| `pytorch-bf16` | PyTorch, with the text encoder and decoder in BF16 too | BF16 | none |
| `executorch-fp32-guard` | ExecuTorch with XNNPACK | FP32 | kept |
| `executorch-fp32-plain` | ExecuTorch with XNNPACK | FP32 | removed |
| `executorch-int8-guard` | ExecuTorch with XNNPACK | INT8 convolution and linear layers | kept: Arm's published recipe |
| `executorch-int8-plain` | ExecuTorch with XNNPACK | INT8 convolution and linear layers | removed |

- **Speed:** 512x512, four steps without guidance, so each timed image holds four denoiser calls. Five processes per version in random order, each after one untimed image.
- **Where the time goes:** one profiled denoiser call per version, at one, two and four threads.
- **Image size:** the same profile at 256x256, 384x384 and 512x512.
- **Images:** 25 guided steps, as Arm publishes, from the same starting noise. Two more images repeat the versions without a guard after a nudge of one part in a million, as a control.
- **What the CPU could do:** peak arithmetic and memory rates from `avl ceilings`.

## Predictions

They come from `scripts/int8_puzzle_predict.py`. Its one assumption is that each group of operators keeps the speed it had in the earlier profile, so only the amount of work changes. Convolution and linear layers follow their arithmetic, and the guard follows the size of the attention matrices.

| Seconds per denoiser call, two threads | 256x256 | 384x384 | 512x512 |
| --- | --- | --- | --- |
| FP32, guard kept | 1.25 | 3.20 | 6.71 |
| FP32, guard removed | 1.16 | 2.78 | 5.39 |
| INT8, guard kept | 0.44 | 1.41 | 3.54 |
| INT8, guard removed | 0.35 | 0.98 | 2.20 |
| **INT8 speedup, guard kept** | **2.81x** | **2.27x** | **1.89x** |
| **INT8 speedup, guard removed** | **3.27x** | **2.84x** | **2.45x** |
| Guard's share of the INT8 call | 20% | 31% | 38% |

1. **Removing the guard does not change the picture.** In FP32 the two images agree to at least 40 dB PSNR. INT8 needs a control, because it magnifies rounding differences by itself: in a miniature model, scaling the starting noise by one part in a million barely touched the FP32 image (signal-to-noise above 100 dB) but moved the INT8 image to about 30 dB. So the INT8 images pass if removing the guard changes the picture no more than that same nudge does, within 3 dB.
2. **It saves the same time at both precisions,** about 1.3 s per call at 512x512, so it helps INT8 more.
3. **INT8 helps less as images grow,** because attention stays in FP32 and grows with the square of the pixel count.
4. **A whole image at Arm's settings** takes 364 s in FP32, 206 s with Arm's INT8 recipe and 139 s without the guard.
5. **PyTorch FP32** takes 5.7 s per call. There is no prediction for BF16, because nothing earlier measured it.

A time counts as wrong if it is more than 15% out at 512x512, or 25% at the smaller sizes. The absolute times apply only to a Neoverse N2. On another CPU, only the ratios are tested.

**What it means for hypothesis H2** (operators left in floating point cap the gain from INT8): H2 is supported for this runtime and CPU if removing the guard raises the INT8 speedup of a call by at least a fifth, and if the largest remaining group is then attention, which is still in FP32.

### One change to this plan

A first attempt on 31 December 2026 stopped before any compiled version had been timed. The published weights gave some layers an unusual memory layout, which ExecuTorch refuses, so weights are now put into the default layout on loading. The repository had also become public, which gives it larger free machines. So the plan went from three processes to five, and gained four threads. The predictions did not change. The only time seen by then was one PyTorch FP32 image: 304 s, against 314 s predicted.

## What it cannot show

- **Why the phone gains even less than this CPU.** The phone has SME2, which also speeds up floating point. In [Arm's own case study](https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/accelerating-on-device-ml-inference-with-executorch-and-arm-sme2) on that phone, SME2 brought FP16 level with INT8 on one core (298 against 304 ms). That is a likely reason, but this CPU has no SME2.
- **Results fit to report.** A shared cloud runner has uncontrolled load. The records are labelled `ci-smoke`, and the findings stay exploratory until they repeat on a controlled machine.
- **Image quality.** One prompt can show that two images are the same. It cannot show that INT8 is good enough.

## How to run it

```bash
uv sync --group backends
scripts/int8_puzzle.sh timing 2
scripts/int8_puzzle.sh sizes 2
scripts/int8_puzzle.sh images 2
```

The last number is the thread count. Use your number of performance cores. The first run downloads about 2 GB, and the compiled models take about 10 GB in `models/`.

## Results

Run on 31 December 2026 from commit `3603f1b`, on GitHub's Arm runner: a Neoverse N2 with four virtual cores. **These results are exploratory.** They come from one type of shared cloud machine, one small model and one prompt.

**The guard takes 37% of the INT8 denoiser's time on this CPU.** With it, INT8 makes a denoiser call 1.91 times faster than FP32. With it removed from both versions, 2.49 times. The picture does not change in any way that INT8 does not cause by itself.

**INT8 is not the best option here.** Ordinary PyTorch in BF16 matches the fastest INT8 denoiser, stays much closer to the FP32 picture for this prompt, needs no compiling, and speeds up the decoder too. *([A later experiment](fp16-attention.md) changes both halves of this: a better INT8 version beats BF16, and with four prompts BF16 stays close for only three.)*

![Time per denoiser call by operator group, and INT8 speedup by image size](figures/int8-puzzle.png)

One profiled call per bar and per point. Dashed lines are the predictions above.

### Time and memory

| Version | One denoiser call (s) | Four-step image (s) | Image at Arm's settings (s) | Peak memory (GB) |
| --- | --- | --- | --- | --- |
| ExecuTorch FP32 | 6.73 [6.72, 6.75] | 55.3 [55.1, 55.8] | 359 | 6.8 |
| ExecuTorch FP32, no guard | 5.35 [5.28, 5.37] | 50.0 [49.2, 50.2] | 291 | 5.2 |
| ExecuTorch INT8, Arm's recipe | 3.52 [3.50, 3.56] | 42.5 [42.3, 42.7] | 202 | 5.8 |
| ExecuTorch INT8, no guard | 2.15 [2.12, 2.16] | 37.0 [36.8, 37.4] | 132 | 4.3 |
| PyTorch FP32 | 5.84 [5.81, 5.85] | 52.0 [51.6, 52.4] | 307 | 4.7 |
| PyTorch BF16 | 2.12 [2.06, 2.18] | 20.2 [19.7, 21.2] | 110 | 4.3 |

Two threads, 512x512. The first two columns are medians of five processes with 95% intervals. "Arm's settings" means 25 guided steps, timed once. Memory is the highest of the five processes and includes the text encoder and the decoder.

The compiled versions behave like Arm's own files, which took 6.72 s and 3.51 s per call on the same type of CPU.

### Did the predictions hold?

1. **Same picture: yes.** The two FP32 images agree to 82 dB, and no pixel value differs by more than 1 in 255. The two INT8 images agree to 28.0 dB, and the nudge control to 27.2 dB, so the guard changes no more than the nudge does.
2. **Same saving at both precisions: yes.** 1.39 s in FP32 and 1.38 s in INT8.
3. **Less help on larger images: yes.** See the figure. The guard costs about 3 ns per attention score at all three sizes. Its share of the INT8 call rises from 20% at 256x256 to 37% at 512x512, and stays at 37% with one, two or four threads.
4. **Whole images: yes.** 359, 202 and 132 s, against 364, 206 and 139 s.
5. **PyTorch FP32: yes.** 5.84 s, against 5.71 s.

Across all 13 call times the median error was 1.7% and the largest 5.3%. This was an easy test, though: the same kernels on the same type of CPU, with only the amount of work changed.

### What it means

**H2 is supported here.** INT8 makes convolution and linear layers 4.8 times faster, but the whole call only 1.9 times. The guard accounts for 48% of that lost speed, attention left in FP32 for 40%, and everything else for 11%. The separate conversions between number formats take only 8 ms.

**H1 holds for this model.** The decoder takes 51% of a four-step image with the slowest denoiser and 76% with the fastest INT8 one.

**Covering more operators matched speeding up fewer of them more.** BF16 made the layers 3.6 times faster and attention 1.7 times faster. INT8 made the layers 4.8 times faster and left attention alone. The denoisers ended level. INT8 keeps one advantage, size: its denoiser file is 0.33 GB, against 0.65 GB of weights in BF16.

**There is room left.** FP32 layers run at 93% of the peak measured on this CPU, but INT8 layers at 56% of theirs.

**The phone is not explained.** Arm's files contain the guard, so the phone pays for it too, but how much is unknown. The same recipe gave 1.78 times for a whole image here and 1.17 times on the phone.

### The pictures

![The same prompt and starting noise in four versions](figures/int8-puzzle-images.jpg)

Prompt: "a small kitchen with a low ceiling". BF16 agrees with FP32 to 41 dB. The INT8 images agree with it to only 22 dB: a different kitchen, equally plausible. One prompt cannot say whether INT8 is good enough. That needs many prompts and proper metrics.

### Found on the way

- **A checkpoint carried a hidden memory layout,** which stopped ExecuTorch and would have changed PyTorch's kernels unnoticed.
- **Our DDIM loop used two settings that the Diffusers pipeline overrides.** The new comparison with that pipeline caught it. This experiment uses a different sampler.
- **INT8 images are fragile.** Changing the starting noise by one part in a million changes the picture visibly.

### Changed since

The version without a guard spent 53 ms per call on scaling the full score matrix. It now scales the queries, which takes 8 ms, so repeating this experiment with newer code gives slightly faster times for it.

### Next

1. Run attention in FP16 inside the INT8 denoiser. **Done:** see [attention in FP16](fp16-attention.md).
2. Speed up the decoder, which is now most of a few-step image.
3. Repeat this page on the M3 Max, to see whether the ranking carries over (H4).

### Records

In `results/exploratory/int8-puzzle/`: `predictions.json`, `timings.jsonl`, `profiles.jsonl`, `images.jsonl` and `ceilings.json`, plus the profile of Arm's own files that the predictions started from. To redraw the figure:

```bash
uv run --group plots scripts/plot_int8_puzzle.py results/exploratory/int8-puzzle figure.png
```
