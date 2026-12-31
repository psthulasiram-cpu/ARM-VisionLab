# Experiment log

Newest first. One entry per session: what was run, what was decided, what went wrong.

## Template

```text
Date and machine:
Question:
Command and commit:
Result files:
What happened:
Decision or next step:
```

## Sessions

```text
Date and machine: 31 December 2026, 19 GitHub Arm runners (Neoverse N2 and V3, 4 vCPU, 16 GB)
Question: Are the faster pictures as good, and does INT8 beat taking fewer steps in the same time?
Command and commit: scripts/image_quality.sh, e9695ec (pilot), aeff1f8 (main run)
Result files: results/published/image-quality/, results/exploratory/image-quality/
What happened: The mix is as good as the original and scores a little higher than BF16 at all four equal
  times. Five of six predictions held. The gain shrinks with time as predicted, but not clearly. CLIP score
  could not see missing steps. On the V3 the pairs do not take equal time.
Decision or next step: Use the mix with 16 steps on an N2. Check PickScore with a blind test by people.
```

```text
Date and machine: 31 December 2026, GitHub Arm runners (Neoverse N2 and V3, 4 vCPU, 16 GB)
Question: Does FP16 attention make the INT8 denoiser faster without adding much error?
Command and commit: scripts/fp16_attention.sh, f1afd82 (first run), 3607dff (N2 timings), 2352f60 (V3)
Result files: results/exploratory/fp16-attention/
What happened: 1.32 times faster per call (1.34 predicted from peak rates). Four of five predictions
  held, and the fourth held for 32 of 40 outputs. The first timings landed on a V3 by chance. A guess that
  the V3's peak is higher than the N2's was wrong.
Decision or next step: Adopt FP16 attention and the BF16 decoder. Repeat on the M3 Max.
```

```text
Date and machine: 31 December 2026, GitHub Arm runner (Neoverse N2, 4 vCPU, 16 GB)
Question: Why does INT8 help image generation so little, and does removing the softmax guard fix it?
Command and commit: scripts/int8_puzzle.sh timing|sizes|images 2, 3603f1b
Result files: results/exploratory/int8-puzzle/
What happened: The guard was 37% of the INT8 call. All five predictions held. BF16 in PyTorch, which
  nothing had predicted, matched the best INT8 denoiser and was fastest for the whole image.
  A first attempt at 63f524c failed: the checkpoint's memory layout stopped ExecuTorch.
Decision or next step: Try FP16 attention inside the INT8 denoiser, then the decoder. Repeat on the M3 Max.
```

```text
Date and machine: 31 December 2026, GitHub Arm runner (Neoverse N2, 2 vCPU, 8 GB)
Question: What do Arm's published Tiny-SD files spend their time on?
Command and commit: scripts/probe/arm_published_tinysd.py, f81e161
Result files: results/exploratory/int8-puzzle/arm-published-files-neoverse-n2.json
What happened: 38% of the INT8 denoiser call went to five operators that guard softmax against masks.
Decision or next step: Write predictions, then compare versions with and without them.
```

```text
Date and machine: 30 December 2026, GitHub Arm runner (Neoverse N2, 2 vCPU, 8 GB)
Question: Do the profiler and operator categories work on Arm at full model size?
Command and commit: avl profile configs/sd15-architecture.yaml, 2b98b7e
Result files: results/exploratory/sd15-profile-neoverse-n2-ci.json
What happened: One generation took 66.6 s. Matrix kernels took 94% to 97% of the time.
Decision or next step: Repeat with real weights on the M3 Max, then sweep threads.
```

## Decisions so far

| Decision | Reason |
| --- | --- |
| A fresh process is the unit of replication | Repeats within a process are not independent |
| Models must be pinned to a commit | A branch name can point to different weights later |
| `VmHWM` for Linux peak memory | `ru_maxrss` reported 913 MB for a 12 MB child process |
| No Git LFS | Weights are downloaded from pinned commits, and raw records are small text files |
| Operator counts and times are kept separate | Data moved is not a proxy for time: 70% of the decoder's data took 6% of its time |
| CI timings are never results | Shared virtual machines have uncontrolled load |
| Weights are loaded in the default memory layout | A checkpoint's own layout changed which kernels ran |
| INT8 images are compared against a nudge control | INT8 turns a rounding-sized change into a visible one |
| Single-call error decides accuracy, not finished INT8 images | Errors cannot feed into the next step, so the numbers repeat |
| "As good as the original" means a PickScore loss under 0.1, not 0.2 | In the pilot, 0.2 would have passed nine steps of BF16 |
| Image scores from test runners count as results | Load cannot change a picture: equal settings gave bit-identical images on every N2 |
| Intervals resample sessions first | Pooling four equal cloud machines gave 95% intervals that missed the truth 13% to 32% of the time in simulation |
| ExecuTorch came before ONNX Runtime | It is the route Arm publishes, so its results explain Arm's own figures |
