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

## Results

Run on 31 December 2026 at commit `aeff1f8`, on GitHub's Arm runners. The pictures come from 16 machines (13 Neoverse N2, 3 V3) and the timings from three others. The scores count as results for Tiny-SD at 512x512. The timings are exploratory.

**The mix is as good as the original.** With 25 steps it scores 0.04 higher (95% interval -0.01 to +0.08), well inside the margin of 0.1.

**In the same time, the mix beats BF16, by a little.** It scores higher at all four times. About 53 of 100 people are predicted to prefer it at 36 s, and 51 at 89 s.

**So 16 steps of the mix are enough.** They take 61 s, against 309 s for the original, and score the same (-0.01, interval -0.06 to +0.04). With BF16, 12 steps in the same time fall short, and the next setting tried, 19 steps, takes 89 s. *(Read off the results afterwards, not predicted.)*

![PickScore against time, the mix against BF16 at equal time, and score against distance moved](figures/image-quality.png)

240 prompts. Scores are differences for the same prompt, and bands and bars are 95% intervals from resampling prompts.

| Time | Steps, mix against BF16 | PickScore difference | Predicted | Prefer the mix |
| --- | --- | --- | --- | --- |
| 36 s | 8 against 6 | +0.13 [+0.07, +0.19] | +0.13 | 53 of 100 |
| 48 s | 12 against 9 | +0.08 [+0.03, +0.14] | +0.07 | 52 of 100 |
| 61 s | 16 against 12 | +0.09 [+0.04, +0.15] | +0.05 | 52 of 100 |
| 89 s | 25 against 19 | +0.06 [+0.01, +0.10] | +0.03 | 51 of 100 |

### Did the predictions hold?

1. **Controls: yes.** Six steps of BF16 scored 0.39 below 25 (0.32 to 0.46). The nudge changed the score by 0.01 (-0.02 to +0.04). Pictures scored 21.3 with their own prompt and 16.9 with another.
2. **Equal steps: yes.**
3. **Shortest time: yes.**
4. **Shrinking gain: not confirmed.** The advantage at 36 s is larger than at 89 s by 0.07, but the interval (-0.01 to +0.15) includes zero.
5. **The model: yes.** All four intervals contain the predicted value, and the average error is 0.02.
6. **Change is not damage: yes.** The mix's pictures move 7.7 times as far from the original as BF16's (LPIPS 0.17 against 0.02), without scoring worse.

The rival expectation did not come true: BF16 did not win at the longer times. That does not contradict Sanyal and Chinchali. Their models, 8-bit formats and gap in cost were different.

By the decision rule, the mix is the better choice at all four times on a Neoverse N2.

### What this does and does not mean

- **The differences are small.** They are clear on average over 240 prompts, not in a single picture. They stay above zero when the intervals are widened to allow for four tests at once, at 89 s only just.
- **At 89 s, extra steps are not the reason.** Going from 19 to 25 steps gained BF16 only 0.02. The rest is a slight preference for the mix at equal steps (+0.03, interval -0.01 to +0.08), which could be a quirk of the score. Sanyal and Chinchali saw a different score reward a change of style caused by quantisation. *(Checked afterwards.)*
- **CLIP score does not settle anything here.** It cannot even see the missing steps of the six-step version (-0.10, interval -0.38 to +0.19). At equal time it shows no clear difference three times and favours BF16 once, at 48 s (-0.30, interval -0.56 to -0.05).
- **The trade depends on the CPU.** On the N2 each pair took equal time within 2%. On the V3 the mix took 6% to 10% longer than BF16, which runs faster there:

| Steps, mix against BF16 | Neoverse N2, two machines (s) | Neoverse V3, one machine (s) |
| --- | --- | --- |
| 8 against 6 | 35.8, 35.6 | 35.6, 33.5 |
| 12 against 9 | 48.3, 47.5 | 48.4, 44.4 |
| 16 against 12 | 60.6, 59.8 | 61.0, 55.4 |
| 25 against 19 | 88.9, 87.2 | 88.7, 82.0 |

### The pictures

![Eight captions drawn by five versions](figures/image-quality-pictures.jpg)

The first caption of each of the run's 16 parts, leaving out captions with people. The six-step pictures on the right are softer and simpler. Tiny-SD's own faults, such as the giraffe's odd neck, are in every version, the original included.

### Next

1. Ask people. A blind test on the same pictures would show whether PickScore's small differences are real.
2. Repeat with a better model, which may lose more to INT8.
3. Time the pairs on the M3 Max. The trade depends on how much faster the mix is per step.
4. Speed up the decoder. It takes about 11 of the 61 seconds.

### Records

In `results/published/image-quality/`: `pilot.jsonl`, `predictions.json` and `scores.jsonl`. The timings are in `results/exploratory/image-quality/timings.jsonl`. GitHub keeps the full-size pictures with [the run](https://github.com/psthulasiram-cpu/ARM-VisionLab/actions/runs/53031376325) for 30 days. To rebuild the numbers and the figure:

```bash
P=results/published/image-quality
uv run scripts/analyse_image_quality.py $P/scores.jsonl $P/predictions.json
uv run scripts/analyse_image_quality.py --times results/exploratory/image-quality/timings.jsonl
uv run --group plots scripts/plot_image_quality.py $P/scores.jsonl $P/predictions.json figure.png
```
