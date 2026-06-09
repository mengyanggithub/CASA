---
name: casa-manual-run-packager
description: 整理 CASA 手动实验 raw log、wandb run 和 checkpoint 路径到 canonical results/manual_runs/<RUN_ID>/；只做 run packaging，不分析结果、不更新 registry/ledger。Use when the user asks to package manual run results, 整理 CASA 实验结果, 把日志整理到 results/manual_runs, or 生成 CASA-v1_E000_R001 结果目录.
---

# CASA Manual Run Packager

## When To Use

Use this skill when the user asks to package raw CASA manual-run artifacts into:

```text
results/manual_runs/<RUN_ID>/
```

This is only run packaging. It prepares canonical files for a later analysis pass.

Do not use this skill to start training, analyze the result, judge success, update `experiments/registry.yaml`, update `memory/experiment_ledger.md`, or write `analysis/run_summaries/`.

## Inputs

Accept any available subset of:

- `--run-id`, for example `CASA-v1_E000_R001`
- `--experiment-id`, for example `CASA-v1_E000`
- `--raw-log`, for example `verl_sql/log.qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau64`
- `--wandb-run`, for example `verl_sql/wandb/latest-run`
- `--checkpoint-path`, for example `verl_sql/checkpoints/...`
- `--launch-script`, for example `verl_sql/examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau16.sh`

## Output Files

Create `results/manual_runs/<RUN_ID>/` with at least:

- `metrics.json`
- `config.yaml`
- `notes.md`
- `commit.txt`
- `log_path.txt` by default, or `logs.txt` only when the user explicitly asks to copy the raw log
- `training_metrics.csv` when a readable `--raw-log` is provided; one row per parsed `step:<n> - key:value` metric line
- `artifact_paths.md`

When `--launch-script` is provided, record it in:

- `metrics.json`
- `artifact_paths.md`
- `notes.md`
- `experiments/launch_scripts.yaml` by default, unless `--no-update-launch-script-map` is set

## Workflow

1. Read `AGENTS.md`, `results/manual_runs/README.md`, `results/inbox/README.md`, `evals/metrics_schema.md`, `evals/success_criteria.md`, `experiments/registry.yaml`, and `memory/code_invariants.md`.
2. Confirm this is a packaging request, not analysis or registry update.
3. Prefer the bundled script:

```bash
python3 .agents/skills/casa-manual-run-packager/scripts/package_manual_run.py --help
```

4. Run a dry run first when paths are uncertain.
5. If the target run folder already exists, do not overwrite it. Ask for confirmation or write to a temporary output root.
6. After packaging, report the files created and any fields that still need human notes.

## Safety Rules

- Never start RL training.
- Never delete artifacts.
- Do not modify `verl_sql` training code.
- Do not modify `references/CASA_New_Idea_decoupled_revised_final.md`.
- Do not update `experiments/registry.yaml`, `memory/experiment_ledger.md`, or `analysis/run_summaries/` unless the user explicitly requests a later analysis/registration stage.
- Updating `experiments/launch_scripts.yaml` from `--launch-script` is allowed as packaging provenance; do not treat that as run analysis or registry update.
- Do not copy checkpoint directories, large wandb binaries, or complete wandb caches. Record their paths in `artifact_paths.md`.
- By default, write `log_path.txt` for raw logs. Copy the raw log to `logs.txt` only with `--copy-log` after explicit user request.

## Script Use

Example for the current tau64 run. This is an example only; do not execute it unless the user asks:

```bash
python3 .agents/skills/casa-manual-run-packager/scripts/package_manual_run.py \
  --run-id CASA-v1_E000_R001 \
  --experiment-id CASA-v1_E000 \
  --raw-log verl_sql/log.qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau64 \
  --wandb-run verl_sql/wandb/latest-run \
  --checkpoint-path verl_sql/checkpoints/... \
  --launch-script verl_sql/examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau64.sh \
  --status completed
```

The script copies only `wandb-run/files/config.yaml`, reads `wandb-summary.json` and `wandb-metadata.json`, extracts best-effort raw-log fields into `metrics.json`, saves per-step raw-log metrics to `training_metrics.csv`, records artifact pointers, and records the launch script path when provided.

## Stage Boundary

- Run packaging: create a canonical `results/manual_runs/<RUN_ID>/` folder from raw materials.
- Run analysis: later, read the packaged folder and write `analysis/run_summaries/`.
- Registry update: later, only after explicit user instruction, update registry/ledger/decision files.
