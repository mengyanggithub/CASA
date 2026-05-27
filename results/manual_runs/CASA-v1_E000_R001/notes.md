# CASA-v1_E000_R001 Notes

## Identity

- run_id: CASA-v1_E000_R001
- family_id: CASA-v1
- experiment_id: CASA-v1_E000
- status: accepted

## Human Completion Check

- Completion rule confirmed by user on 2026-05-27: for E000, more than 200 global steps counts as a completed run.
- This run reached global step 216, so it is treated as completed for baseline anchoring.
- Seed was not recorded; do not use this run for multi-seed or reproducibility claims.
- No additional interruption/resume/crash note was recorded in this package.
- Config/log confirm MATH-500 eval, GSM8K train, tau=64 stale data, and `actor_rollout_ref.rollout.calculate_log_probs=true`.

## Packaging Notes

- WandB URL and tensorboard URL are not recorded in this package.
- `logs.txt` was not copied; `log_path.txt` and `training_metrics.csv` were recorded.

## Analysis Boundary

This folder is packaged raw material only. Do not treat this file as run analysis.
