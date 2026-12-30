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

## Decisions so far

| Decision | Reason |
| --- | --- |
| A fresh process is the unit of replication | Repeats within a process are not independent |
| Models must be pinned to a commit | A branch name can point to different weights later |
| `VmHWM` for Linux peak memory | `ru_maxrss` reported 913 MB for a 12 MB child process |
| No Git LFS | Weights are downloaded from pinned commits, and raw records are small text files |
| CI timings are never results | Shared virtual machines have uncontrolled load |
