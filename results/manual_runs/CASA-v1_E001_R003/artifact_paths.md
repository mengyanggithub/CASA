# CASA-v1_E001_R003 Artifact Paths

Large artifacts are not copied by default.

- raw_log: /mnt/bn/sophon-exp-hl/exp/yangmeng/RL-code/CASA-E000-E003-codeprep/verl_sql/log.run_qwen2_5_math_7b_grpo_gsm8k_math500_e001_diagnostic_tau16
- raw_log_copied_to_logs_txt: False
- training_metrics_csv: training_metrics.csv
- wandb_run: /mnt/bn/sophon-exp-hl/exp/yangmeng/RL-code/CASA-E000-E003-codeprep/verl_sql/wandb/run-20260619_194555-run_20260619_a8163396
- checkpoint_path: /mnt/bn/sophon-exp-hl/exp/yangmeng/RL-code/CASA-E000-E003-codeprep/verl_sql/checkpoints/verl_grpo_casa_gsm8k_math500/CASA-v1_E001_qwen2_5_math_7b_diagnostic_tau16
- launch_script: /mnt/bn/sophon-exp-hl/exp/yangmeng/RL-code/CASA-E000-E003-codeprep/verl_sql/examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_e001_diagnostic_tau16.sh
- launch_script_map: experiments/launch_scripts.yaml

## Notes

- Checkpoints are path-only references.
- Full wandb cache/binaries are path-only references.
- Raw logs are path-only by default unless `--copy-log` was explicitly used.
- Launch scripts are path-only references.
