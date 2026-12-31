# Image quality: are the faster pictures as good?

[The last experiment](fp16-attention.md) found the fastest version of Tiny-SD on a Neoverse N2: INT8 layers, FP16 attention and a BF16 decoder, called the mix here. At equal steps it is 1.3 times faster than PyTorch in BF16. That is only worth something if its pictures hold up, so this experiment asks two questions:

1. **Equal steps:** are the mix's pictures as good as the original's, which is PyTorch in FP32?
2. **Equal time:** the mix makes four steps in the time BF16 needs for three. Does the fourth step gain more than INT8 loses? If not, taking fewer steps in BF16 is the simpler way to be fast.

## What is already known

Neither question is new. These two papers come closest (main sections read):

- [Sanyal and Chinchali (2026)](https://doi.org/10.48550/arXiv.2612.02199) ask the second question for six text-to-image models. With 5 or 6 FP16 steps against 10 steps with 8-bit activations, 8-bit wins on all six, and by less as the time budget grows. But their costs are modelled for a GPU. When they timed real kernels, 8-bit was slower than FP16 in 15 of 18 cases, and they say that an edge device has to be measured.
- [Mussa et al. (2026)](https://doi.org/10.48550/arXiv.2612.39266) compare ways to speed up image editing with taking fewer steps at the same speed. Fewer steps is hard to beat. They also show that a good picture and a picture close to the original are different goals.

What this experiment adds is the setting: time measured on an Arm CPU, where the INT8 kernels really are faster.

## Ten versions

| Version | Steps | Seconds per image |
| --- | --- | --- |
| PyTorch FP32, the original | 25 | 309 |
| PyTorch BF16 | 6, 9, 12, 19, 25 | 36, 48, 60, 89, 114 |
| The mix | 8, 12, 16, 25 | 36, 48, 61, 89 |

Times are for a Neoverse N2 with two threads. FP32 was timed directly. The others follow from [the measured time](fp16-attention.md#time-and-memory) of one denoiser call (1.55 s for the mix, 2.05 s for BF16), two calls per step because guidance is on, and 11.2 s for the text encoder and decoder. The four pairs that should take equal time are also timed directly.

Everything else is equal: Tiny-SD at 512x512, the DPM-Solver++ sampler, guidance 7.5, and for each prompt the same starting noise.

## Prompts

[prompts/coco-val2014.tsv](../prompts/coco-val2014.tsv) holds 500 captions from [COCO](https://doi.org/10.48550/arXiv.1504.00325), drawn at random and not selected. Rows 1 to 24 are for the pilot only. COCO captions describe plain scenes that a small model can draw, and Sanyal and Chinchali use them too.

## How a picture is judged

| Measure | Question | Role |
| --- | --- | --- |
| [PickScore](https://doi.org/10.52202/075280-1594) | Would people like it for this prompt? | Decides |
| [CLIP score](https://doi.org/10.18653/v1/2021.emnlp-main.595) | Does it show what the prompt says? | Supports |
| [LPIPS](https://doi.org/10.1109/CVPR.2018.00068) to the original | Did the picture change? | Not a judgement of quality |

PickScore was trained on people's choices between generated images. For COCO captions, its authors report a rank correlation of 0.92 with people when it ranks nine models. It also has a natural scale: a difference of *d* predicts that a share 1 / (1 + e^-d) of people prefer the picture.

PickScore can see quantisation damage as well as missing steps. In Sanyal and Chinchali's tests, 4-bit activations lowered it clearly on four of six models, by up to 3.3.

FID is left out because it needs thousands of images.

## Controls

- **Damage must show.** BF16 with 6 steps must score clearly below BF16 with 25. If it does not, PickScore cannot see a loss of quality here, and there is no verdict.
- **Chance must not.** The mix runs a second time with its starting noise scaled by one part in a million. The two sets of pictures differ, but neither is better, so their scores must not differ clearly.
- **The right prompt must matter.** A picture must score higher with its own prompt than with another picture's.

## Why shared machines are good enough here

Load on a shared machine disturbs timings. It cannot change a picture: in the last experiment, every version gave bit-identical images in all 20 runs on four Neoverse N2 machines. The scores therefore count as results, while the timings stay exploratory. PyTorch in BF16 gives slightly different images on a Neoverse V3, so each record names its CPU.

## Pilot

Run on 31 December 2026 at commit `e9695ec`: 24 prompts, all ten versions and the control. It was for three things only.

- **The controls work.** BF16 with 6 steps scored 0.31 below BF16 with 25 (95% interval 0.15 to 0.46). The nudge changed the mix's score by 0.02 (-0.07 to +0.10). Pictures scored about 4 points higher with their own prompt than with another.
- **Sample size.** Scores of two versions for the same prompt differ with a standard deviation of 0.45 at most. With 240 prompts a 95% interval then reaches 0.06 to each side, and a true difference of 0.1 would show 93% of the time.
- **The margin.** I had planned to call a version as good as the original if it lost less than 0.2. In the pilot that would have passed BF16 with only 9 steps, so the margin is now 0.1. At 0.1, 52.5 of 100 people are predicted to prefer the original.

## Predictions

Written before the main run, from a model with two parts. Quality grows with steps as -a / steps², because the sampler is a second-order method, and INT8 costs the same at any number of steps. The pilot gives a = 8.3 and an INT8 cost that cannot be told from zero (+0.02, interval -0.07 to +0.12). `scripts/predict_image_quality.py` computes the numbers.

| Time | Steps, mix against BF16 | Predicted PickScore difference |
| --- | --- | --- |
| 36 s | 8 against 6 | +0.13 |
| 48 s | 12 against 9 | +0.07 |
| 61 s | 16 against 12 | +0.05 |
| 89 s | 25 against 19 | +0.03 |

1. **Controls.** All three hold again.
2. **Equal steps.** With 25 steps the mix is as good as the original: the whole interval lies above -0.1.
3. **Shortest time.** At 36 s the mix is clearly better than BF16.
4. **Shrinking gain.** The advantage at 36 s is clearly larger than at 89 s.
5. **The model.** At least three of the four measured intervals contain the predicted value.
6. **Change is not damage.** With 25 steps, the mix's pictures move at least three times as far from the original as BF16's (LPIPS), although prediction 2 holds.

**The rival expectation.** Sanyal and Chinchali's tests point the other way for longer times. For the two models they tried with 10 FP16 steps against 15 with 8-bit activations, PickScore preferred FP16, by 0.09 and 0.10. My model cannot produce such a crossover, because the pilot saw no cost of INT8. If the mix is worse at 61 s or 89 s, they were right and the model is wrong. (Added while the main run was under way, before any of its results were seen.)

## Decision rule

- **At each time,** the mix is the better choice if its 95% interval lies above zero, and BF16 with fewer steps if it lies below. If zero is inside, BF16 is preferred, because it needs no compiling.
- **If BF16 is clearly better at some time,** the last experiment's advice to use the mix is withdrawn for that time.
- **If a control fails,** there is no verdict.

The main run uses rows 25 to 264, all of them, with no early look.

## What it cannot show

- **People's judgement.** PickScore is a model of it. Scores this close should be checked with real people.
- **Other models.** Tiny-SD is small and weak. A better model may lose more to INT8.
- **Other machines.** The INT8 pictures would be the same on another CPU with the same kernels, but the time that four steps take would not.

## How to run it

```bash
uv sync --group backends --group quality
scripts/image_quality.sh 1-4 4      # rows of the prompt file, threads
scripts/image_quality.sh timing 2
uv run scripts/analyse_image_quality.py results/raw/image-quality/scores-*.jsonl
```

One prompt takes about 9 minutes on a 4-core cloud machine, plus a download of about 8 GB the first time.
