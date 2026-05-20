# CASA Baseline Plan

当前 baseline 应优先通过 `CASA-v1_E000` 固定。

Baseline anchoring 必须记录：

- model / train dataset / eval dataset；
- RL algorithm；
- tau / staleness；
- seed；
- commit / branch / config hash；
- KL spike / accuracy / throughput；
- behavior logprob availability。

不要在 baseline run 中启用 CASA projection、risk controller、CASA-k 或 multi-version。
