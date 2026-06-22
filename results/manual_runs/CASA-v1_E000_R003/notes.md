# CASA-v1_E000_R003 Notes

## Identity

- run_id: CASA-v1_E000_R003
- family_id: CASA-v1
- experiment_id: CASA-v1_E000
- status: interrupted

## Human Completion Check

- TODO: Did the run finish the intended target steps?
- TODO: Record seed.
- TODO: Record any interruption, resume, crash, or manual intervention.
- TODO: Confirm eval dataset, prompt template, reward function, and behavior log-prob semantics.

## Packaging Notes

- TODO: Add any missing wandb URL, tensorboard URL, or external artifact pointer.
- TODO: Confirm launch script: verl_sql/examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_e000_baseline_tau64.sh
- TODO: State whether `logs.txt` was copied or only `log_path.txt` was recorded.
- `casa_projection_enabled` was corrected to false during packaging: raw log, copied wandb config, and launch wrapper all show `use_casa=false` / `casa_apply_projection=false`; the packager's generic text hint had matched `casa_strict_projection_branch=True`.

## Analysis Boundary

This folder is packaged raw material only. Do not treat this file as run analysis.
