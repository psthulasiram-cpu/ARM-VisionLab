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
