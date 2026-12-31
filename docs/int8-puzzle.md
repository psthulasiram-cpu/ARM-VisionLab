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
