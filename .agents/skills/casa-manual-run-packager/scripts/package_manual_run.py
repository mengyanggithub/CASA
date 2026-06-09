#!/usr/bin/env python3
"""Package CASA manual-run artifacts into a canonical run folder.

This script only reads artifacts, copies small metadata/config files, and writes
packaging outputs. It never starts training, deletes artifacts, or updates CASA
registry/ledger/analysis files.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


FLOAT_RE = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
RUN_RE = re.compile(r"^(CASA-v\d+)_E\d{3}_R\d{3}$")
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
STEP_METRIC_RE = re.compile(r"\bstep\s*:\s*(\d+)\s+-\s+(.*)")
TRAINING_METRICS_FILE = "training_metrics.csv"
TRAINING_BASE_COLUMNS = ["log_line", "step"]

SCHEMA_FIELDS = [
    "run_id",
    "family_id",
    "experiment_id",
    "branch",
    "commit",
    "config_path",
    "launch_script",
    "config_hash",
    "seed",
    "parent_run",
    "model",
    "train_dataset",
    "eval_dataset",
    "rl_algorithm",
    "staleness_tau",
    "rollout_correction",
    "prompt_template_version",
    "reward_function_version",
    "behavior_logprob_available",
    "best_validation_accuracy",
    "last_validation_accuracy",
    "mean_last_accuracy_over_seeds",
    "reward_mean",
    "reward_std",
    "actor_kl_mean",
    "actor_kl_max",
    "kl_spike_count",
    "importance_ratio_tail",
    "validation_dip_after_spike",
    "seed_variance",
    "training_collapse_step",
    "casa/drift_norm",
    "casa/update_norm",
    "casa/alignment",
    "casa/alignment_cap",
    "casa/projection_alpha",
    "casa/projection_rate",
    "casa/projection_strength",
    "casa/drift_pred_before",
    "casa/drift_pred_after",
    "casa/risk_log1p",
    "casa/metric_mean",
    "casa/metric_max",
    "casa/omega",
    "casa/huber_k3_drift",
    "casa/drift_clip_pos_rate",
    "casa/drift_clip_neg_rate",
    "casa/ratio_mean",
    "casa/ratio_max",
    "casa/denominator_H",
    "casa/denominator_skip_rate",
    "casa/layer_budget_sum",
    "casa/global_budget",
    "throughput_tokens_per_second",
    "wall_clock_time",
    "gpu_hours",
    "max_memory_allocated",
    "extra_backward_count",
    "metrics_file",
    "config_file",
    "log_file",
    "checkpoint_path",
    "wandb_url",
    "tensorboard_url",
    "notes_file",
]

EXTRA_FIELDS = [
    "status",
    "last_global_step",
    "target_total_steps",
    "casa_diagnostics_enabled",
    "casa_projection_enabled",
    "training_metrics_file",
    "training_metrics_rows",
    "training_metrics_columns",
]

DEFAULT_LAUNCH_SCRIPT_MAP = Path("experiments/launch_scripts.yaml")

CANONICAL_CASA_FIELDS = [field for field in SCHEMA_FIELDS if field.startswith("casa/")]

SUMMARY_ALIASES = {
    "global_step": "last_global_step",
    "_step": "last_global_step",
    "trainer/global_step": "last_global_step",
    "train/global_step": "last_global_step",
    "training/global_step": "last_global_step",
    "total_steps": "target_total_steps",
    "total_training_steps": "target_total_steps",
    "trainer/total_training_steps": "target_total_steps",
    "max_steps": "target_total_steps",
    "validation/accuracy": "last_validation_accuracy",
    "val/accuracy": "last_validation_accuracy",
    "eval/accuracy": "last_validation_accuracy",
    "validation_accuracy": "last_validation_accuracy",
    "val_accuracy": "last_validation_accuracy",
    "eval_accuracy": "last_validation_accuracy",
    "best_validation/accuracy": "best_validation_accuracy",
    "best_validation_accuracy": "best_validation_accuracy",
    "best_val_accuracy": "best_validation_accuracy",
    "best_eval_accuracy": "best_validation_accuracy",
    "train/throughput_tokens_per_second": "throughput_tokens_per_second",
    "throughput/tokens_per_second": "throughput_tokens_per_second",
    "throughput_tokens_per_second": "throughput_tokens_per_second",
    "tokens_per_second": "throughput_tokens_per_second",
    "perf/throughput": "throughput_tokens_per_second",
    "actor/kl_mean": "actor_kl_mean",
    "actor_kl_mean": "actor_kl_mean",
    "actor/kl_max": "actor_kl_max",
    "actor_kl_max": "actor_kl_max",
    "reward/mean": "reward_mean",
    "reward_mean": "reward_mean",
    "reward/std": "reward_std",
    "reward_std": "reward_std",
    "train/seed": "seed",
    "seed": "seed",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Package CASA manual-run artifacts into results/manual_runs/<RUN_ID>/ "
            "without training, deleting artifacts, or updating registry/ledger files."
        )
    )
    parser.add_argument("--run-id", required=True, help="Canonical run id, e.g. CASA-v1_E000_R001.")
    parser.add_argument("--experiment-id", help="Experiment id, e.g. CASA-v1_E000. Inferred from run id if omitted.")
    parser.add_argument("--raw-log", type=Path, help="Raw training/eval log path.")
    parser.add_argument("--wandb-run", type=Path, help="WandB run directory, e.g. verl_sql/wandb/latest-run.")
    parser.add_argument("--checkpoint-path", type=Path, help="Checkpoint root/path to record, not copy.")
    parser.add_argument("--launch-script", type=Path, help="Training launch script used for this manual run.")
    parser.add_argument(
        "--launch-script-map",
        type=Path,
        default=DEFAULT_LAUNCH_SCRIPT_MAP,
        help=f"Experiment-to-launch-script map to update when --launch-script is provided. Default: {DEFAULT_LAUNCH_SCRIPT_MAP}.",
    )
    parser.add_argument(
        "--no-update-launch-script-map",
        action="store_true",
        help="Record --launch-script in the run folder only; do not update experiments/launch_scripts.yaml.",
    )
    parser.add_argument("--output-root", type=Path, default=Path("results/manual_runs"), help="Output root. Default: results/manual_runs.")
    parser.add_argument("--copy-log", action="store_true", help="Copy raw log to logs.txt. Default is to write log_path.txt only.")
    parser.add_argument("--status", help="Optional run status, e.g. partial, completed, or interrupted.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions and extracted preview without writing files.")
    return parser.parse_args()


def utc_now() -> str:
    return _dt.datetime.now(tz=_dt.timezone.utc).isoformat(timespec="seconds")


def infer_experiment_id(run_id: str) -> str | None:
    parts = run_id.split("_")
    if len(parts) >= 2:
        return "_".join(parts[:2])
    return None


def infer_family_id(run_id: str, experiment_id: str | None) -> str | None:
    if experiment_id and "_" in experiment_id:
        return experiment_id.split("_", 1)[0]
    match = RUN_RE.match(run_id)
    if match:
        return match.group(1)
    if "_" in run_id:
        return run_id.split("_", 1)[0]
    return None


def safe_resolve(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.expanduser().resolve(strict=False))
    except OSError:
        return str(path)


def workspace_relative(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        resolved = path.expanduser().resolve(strict=False)
        cwd = Path.cwd().resolve(strict=False)
        return str(resolved.relative_to(cwd))
    except (OSError, ValueError):
        return str(path)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_git(args: list[str]) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = result.stdout.strip()
    return value or None


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def scalar(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"true", "false"}:
            return text.lower() == "true"
        try:
            number = float(text)
        except ValueError:
            return text or None
        if not math.isfinite(number):
            return None
        return int(number) if number.is_integer() else number
    return None


def normalize_key(key: str) -> str:
    return key.strip().lower().replace(" ", "_").replace("-", "_")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def parse_training_metric_value(raw_value: str) -> Any:
    text = strip_ansi(raw_value).strip()
    if not text:
        return None

    bool_match = re.match(r"(true|false)(?=$|[^\w])", text, flags=re.IGNORECASE)
    if bool_match:
        return bool_match.group(1).lower() == "true"

    null_match = re.match(r"(null|none)(?=$|[^\w])", text, flags=re.IGNORECASE)
    if null_match:
        return None

    number_match = re.match(rf"({FLOAT_RE})(?=$|[^\w.+-])", text)
    if number_match:
        try:
            value = float(number_match.group(1))
        except ValueError:
            value = None
        if value is not None and math.isfinite(value):
            return int(value) if value.is_integer() else value

    return scalar(text)


def parse_training_metric_line(line: str, log_line: int) -> dict[str, Any] | None:
    clean = strip_ansi(line).strip()
    match = STEP_METRIC_RE.search(clean)
    if not match:
        return None

    row: dict[str, Any] = {"log_line": log_line, "step": int(match.group(1))}
    for segment in match.group(2).split(" - "):
        if ":" not in segment:
            continue
        key, raw_value = segment.split(":", 1)
        key = key.strip()
        if not key:
            continue
        value = parse_training_metric_value(raw_value)
        if value is not None:
            row[key] = value
    return row


def extract_training_metrics(raw_log: Path | None) -> list[dict[str, Any]]:
    if raw_log is None or not raw_log.is_file():
        return []

    rows: list[dict[str, Any]] = []
    try:
        handle = raw_log.open("r", encoding="utf-8", errors="ignore")
    except OSError:
        return rows

    with handle:
        for log_line, raw_line in enumerate(handle, start=1):
            for logical_line in raw_line.replace("\r", "\n").splitlines():
                row = parse_training_metric_line(logical_line, log_line)
                if row is not None:
                    rows.append(row)
    return rows


def training_metric_columns(rows: list[dict[str, Any]]) -> list[str]:
    columns = list(TRAINING_BASE_COLUMNS)
    seen = set(columns)
    for row in rows:
        for key in row:
            if key not in seen:
                columns.append(key)
                seen.add(key)
    return columns


def write_training_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    columns = training_metric_columns(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in columns})
    return columns


def flatten_summary(data: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if not isinstance(data, dict):
        return []
    items: list[tuple[str, Any]] = []
    for key, value in data.items():
        key_text = str(key)
        full_key = f"{prefix}/{key_text}" if prefix else key_text
        if isinstance(value, dict) and "_type" not in value:
            items.extend(flatten_summary(value, full_key))
        else:
            items.append((full_key, value))
    return items


def apply_summary(metrics: dict[str, Any], summary_path: Path | None) -> None:
    if summary_path is None or not summary_path.is_file():
        return
    data = load_json(summary_path)
    for key, raw_value in flatten_summary(data):
        value = scalar(raw_value)
        if value is None:
            continue
        norm = normalize_key(key)
        if key in metrics:
            metrics[key] = value
            continue
        if norm in metrics:
            metrics[norm] = value
            continue
        alias = SUMMARY_ALIASES.get(norm) or SUMMARY_ALIASES.get(key)
        if alias in metrics:
            metrics[alias] = value
            continue
        if "best" in norm and ("acc" in norm or "accuracy" in norm):
            metrics["best_validation_accuracy"] = value
        elif any(tag in norm for tag in ("validation", "val", "eval")) and ("acc" in norm or "accuracy" in norm):
            metrics["last_validation_accuracy"] = value
        elif "throughput" in norm and ("token" in norm or norm.endswith("_tps") or norm in {"throughput", "perf/throughput"}):
            metrics["throughput_tokens_per_second"] = value


def value_after_key(line: str, key_pattern: str) -> Any:
    pattern = rf"{key_pattern}\s*[:=]\s*({FLOAT_RE}|true|false|null|none)"
    match = re.search(pattern, line, flags=re.IGNORECASE)
    if not match:
        return None
    text = match.group(1)
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    if text.lower() in {"null", "none"}:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return int(value) if value.is_integer() else value


def extract_exact_metric(line: str, key: str) -> Any:
    quoted = rf"['\"]?{re.escape(key)}['\"]?"
    return value_after_key(line, quoted)


def extract_last_float(pattern: str, line: str) -> float | None:
    matches = re.findall(pattern, line, flags=re.IGNORECASE)
    if not matches:
        return None
    raw = matches[-1]
    if isinstance(raw, tuple):
        raw = next((part for part in reversed(raw) if part), "")
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def bool_hint(line: str, required_terms: list[str]) -> bool | None:
    lower = line.lower()
    if not all(term in lower for term in required_terms):
        return None
    negative = ("false", "disabled", "disable", "missing", "not available", "unavailable", "none", "off")
    positive = ("true", "enabled", "enable", "available", "present", "on")
    if any(word in lower for word in negative):
        return False
    if any(word in lower for word in positive):
        return True
    return True


def update_raw_log_metrics(metrics: dict[str, Any], raw_log: Path | None) -> None:
    if raw_log is None:
        return

    for text in (str(raw_log), raw_log.name):
        tau = extract_last_float(r"(?:stale[_-]?tau|staleness[_-]?tau|tau)[_=:-]?(\d+)", text)
        if tau is not None:
            metrics["staleness_tau"] = int(tau)

    if not raw_log.is_file():
        return

    try:
        handle = raw_log.open("r", encoding="utf-8", errors="ignore")
    except OSError:
        return

    with handle:
        for line in handle:
            for field in CANONICAL_CASA_FIELDS:
                value = extract_exact_metric(line, field)
                if value is not None:
                    metrics[field] = value
                    metrics["casa_diagnostics_enabled"] = True
                    if field.startswith("casa/projection_") or field in {"casa/drift_pred_before", "casa/drift_pred_after"}:
                        metrics["casa_projection_enabled"] = True

            tau = extract_last_float(r"(?:stale[_\s/-]?tau|staleness[_\s/-]?tau|tau)\s*[:=]\s*(\d+)", line)
            if tau is not None:
                metrics["staleness_tau"] = int(tau)

            global_step = extract_last_float(r"global[_\s/-]*step['\"]?\s*[:=]\s*(\d+)", line)
            if global_step is not None:
                metrics["last_global_step"] = int(global_step)

            total_steps = extract_last_float(
                r"(?:target[_\s/-]*total[_\s/-]*steps|total[_\s/-]*(?:training[_\s/-]*)?steps|max[_\s/-]*steps)['\"]?\s*[:=]\s*(\d+)",
                line,
            )
            if total_steps is not None:
                metrics["target_total_steps"] = int(total_steps)

            val_acc = extract_last_float(
                rf"(?:validation|validate|val|eval)[\w/.\-@ ]*(?:accuracy|acc)[\w/.\-@ ]*['\"]?\s*[:=]\s*({FLOAT_RE})",
                line,
            )
            if val_acc is not None:
                metrics["last_validation_accuracy"] = val_acc
                best = metrics.get("best_validation_accuracy")
                if best is None or val_acc > best:
                    metrics["best_validation_accuracy"] = val_acc

            throughput = extract_last_float(
                rf"(?:throughput[_\s/-]*)?(?:tokens[_\s/-]*per[_\s/-]*second|tokens/s|tok/s|tps)['\"]?\s*[:=]\s*({FLOAT_RE})",
                line,
            )
            if throughput is None:
                throughput = extract_last_float(rf"({FLOAT_RE})\s*(?:tokens/s|tok/s|tps)\b", line)
            if throughput is not None:
                metrics["throughput_tokens_per_second"] = throughput

            behavior = bool_hint(line, ["behavior", "logprob"])
            if behavior is not None:
                metrics["behavior_logprob_available"] = behavior

            casa_diag = bool_hint(line, ["casa", "diagnostic"])
            if casa_diag is not None:
                metrics["casa_diagnostics_enabled"] = casa_diag

            casa_projection = bool_hint(line, ["casa", "projection"])
            if casa_projection is not None:
                metrics["casa_projection_enabled"] = casa_projection


def metadata_paths(wandb_run: Path | None) -> tuple[Path | None, Path | None, Path | None]:
    if wandb_run is None:
        return None, None, None
    files_dir = wandb_run / "files"
    return files_dir / "config.yaml", files_dir / "wandb-summary.json", files_dir / "wandb-metadata.json"


def extract_wandb_metadata(metadata_path: Path | None) -> dict[str, Any]:
    data = load_json(metadata_path) if metadata_path and metadata_path.is_file() else None
    if not isinstance(data, dict):
        return {}
    git_data = data.get("git") if isinstance(data.get("git"), dict) else {}
    return {
        "commit": git_data.get("commit") or data.get("git_commit") or data.get("commit"),
        "remote": git_data.get("remote") or data.get("git_remote"),
        "host": data.get("host"),
        "python": data.get("python"),
        "program": data.get("program"),
        "code_path": data.get("codePath") or data.get("code_path"),
    }


def init_metrics(args: argparse.Namespace, experiment_id: str | None, family_id: str | None) -> dict[str, Any]:
    metrics = {field: None for field in [*SCHEMA_FIELDS, *EXTRA_FIELDS]}
    metrics.update(
        {
            "run_id": args.run_id,
            "family_id": family_id,
            "experiment_id": experiment_id,
            "status": args.status,
            "launch_script": safe_resolve(args.launch_script),
            "metrics_file": "metrics.json",
            "config_file": "config.yaml",
            "log_file": "logs.txt" if args.copy_log else "log_path.txt",
            "checkpoint_path": safe_resolve(args.checkpoint_path),
            "notes_file": "notes.md",
        }
    )
    return metrics


def write_text(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def load_launch_script_map(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "launch_scripts_version": 1,
            "language": "zh-CN",
            "notes": "CASA experiment/run to training launch script mapping. Paths are repo-relative when possible.",
            "experiments": {},
        }
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to update the launch script map.") from exc
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except OSError as exc:
        raise RuntimeError(f"could not read launch script map: {path}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"launch script map is not a YAML mapping: {path}")
    data.setdefault("launch_scripts_version", 1)
    data.setdefault("language", "zh-CN")
    data.setdefault("notes", "CASA experiment/run to training launch script mapping. Paths are repo-relative when possible.")
    data.setdefault("experiments", {})
    if not isinstance(data["experiments"], dict):
        raise RuntimeError(f"launch script map experiments field is not a mapping: {path}")
    return data


def dump_launch_script_map(path: Path, data: dict[str, Any]) -> None:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to update the launch script map.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def launch_script_key(metrics: dict[str, Any], launch_script: Path) -> str:
    tau = metrics.get("staleness_tau")
    if isinstance(tau, int):
        return f"tau{tau}"
    if isinstance(tau, float) and tau.is_integer():
        return f"tau{int(tau)}"
    match = re.search(r"(?:stale[_-]?tau|casa[_-]?minimal[_-]?tau|tau)(\d+)", str(launch_script), flags=re.IGNORECASE)
    if match:
        return f"tau{match.group(1)}"
    return "provided"


def update_launch_script_map(args: argparse.Namespace, experiment_id: str | None, family_id: str | None, metrics: dict[str, Any]) -> None:
    if args.launch_script is None or args.no_update_launch_script_map:
        return

    data = load_launch_script_map(args.launch_script_map)
    experiments = data.setdefault("experiments", {})
    if not isinstance(experiments, dict):
        raise RuntimeError("launch script map experiments field is not a mapping.")

    exp_key = experiment_id or "unknown_experiment"
    exp_entry = experiments.setdefault(exp_key, {})
    if not isinstance(exp_entry, dict):
        raise RuntimeError(f"launch script map entry is not a mapping: {exp_key}")
    exp_entry.setdefault("family_id", family_id)
    exp_entry.setdefault("canonical_scripts", {})
    exp_entry.setdefault("runs", {})

    canonical_scripts = exp_entry["canonical_scripts"]
    runs = exp_entry["runs"]
    if not isinstance(canonical_scripts, dict) or not isinstance(runs, dict):
        raise RuntimeError(f"launch script map entry has invalid shape: {exp_key}")

    script_rel = workspace_relative(args.launch_script) or str(args.launch_script)
    key = launch_script_key(metrics, args.launch_script)
    canonical_scripts.setdefault(key, script_rel)
    runs[args.run_id] = {
        "launch_script": script_rel,
        "launch_script_abs": safe_resolve(args.launch_script),
        "recorded_at_utc": utc_now(),
        "status": args.status,
    }
    dump_launch_script_map(args.launch_script_map, data)


def build_commit_text(
    args: argparse.Namespace,
    metadata: dict[str, Any],
    current_head: str | None,
    current_branch: str | None,
) -> str:
    lines = [
        f"run_id: {args.run_id}",
        f"run_commit: {metadata.get('commit') or current_head or 'null'}",
        f"current_head_if_available: {current_head or 'null'}",
        f"branch_if_available: {current_branch or 'null'}",
        f"wandb_metadata_commit: {metadata.get('commit') or 'null'}",
        f"wandb_metadata_remote: {metadata.get('remote') or 'null'}",
        f"wandb_metadata_host: {metadata.get('host') or 'null'}",
        f"wandb_metadata_python: {metadata.get('python') or 'null'}",
        f"wandb_metadata_program: {metadata.get('program') or 'null'}",
        f"wandb_metadata_code_path: {metadata.get('code_path') or 'null'}",
        f"packaged_at_utc: {utc_now()}",
    ]
    return "\n".join(lines) + "\n"


def build_notes(args: argparse.Namespace, experiment_id: str | None, family_id: str | None) -> str:
    return f"""# {args.run_id} Notes

## Identity

- run_id: {args.run_id}
- family_id: {family_id or 'TODO'}
- experiment_id: {experiment_id or 'TODO'}
- status: {args.status or 'TODO: partial/completed/interrupted'}

## Human Completion Check

- TODO: Did the run finish the intended target steps?
- TODO: Record seed.
- TODO: Record any interruption, resume, crash, or manual intervention.
- TODO: Confirm eval dataset, prompt template, reward function, and behavior log-prob semantics.

## Packaging Notes

- TODO: Add any missing wandb URL, tensorboard URL, or external artifact pointer.
- TODO: Confirm launch script: {workspace_relative(args.launch_script) or 'TODO'}
- TODO: State whether `logs.txt` was copied or only `log_path.txt` was recorded.

## Analysis Boundary

This folder is packaged raw material only. Do not treat this file as run analysis.
"""


def build_artifact_paths(args: argparse.Namespace) -> str:
    raw_log = safe_resolve(args.raw_log)
    wandb_run = safe_resolve(args.wandb_run)
    checkpoint = safe_resolve(args.checkpoint_path)
    launch_script = safe_resolve(args.launch_script)
    launch_script_map = workspace_relative(args.launch_script_map) if args.launch_script and not args.no_update_launch_script_map else None
    training_csv = TRAINING_METRICS_FILE if args.raw_log and args.raw_log.is_file() else "null"
    return f"""# {args.run_id} Artifact Paths

Large artifacts are not copied by default.

- raw_log: {raw_log or 'null'}
- raw_log_copied_to_logs_txt: {bool(args.copy_log and args.raw_log)}
- training_metrics_csv: {training_csv}
- wandb_run: {wandb_run or 'null'}
- checkpoint_path: {checkpoint or 'null'}
- launch_script: {launch_script or 'null'}
- launch_script_map: {launch_script_map or 'null'}

## Notes

- Checkpoints are path-only references.
- Full wandb cache/binaries are path-only references.
- Raw logs are path-only by default unless `--copy-log` was explicitly used.
- Launch scripts are path-only references.
"""


def write_placeholder_config(target: Path, args: argparse.Namespace) -> None:
    write_text(
        target / "config.yaml",
        "\n".join(
            [
                "# TODO: Original wandb-run/files/config.yaml was not available during packaging.",
                f"run_id: {args.run_id}",
                f"experiment_id: {args.experiment_id or infer_experiment_id(args.run_id) or 'null'}",
                "",
            ]
        ),
    )


def package(args: argparse.Namespace) -> int:
    experiment_id = args.experiment_id or infer_experiment_id(args.run_id)
    family_id = infer_family_id(args.run_id, experiment_id)
    target = args.output_root / args.run_id
    config_src, summary_path, metadata_path = metadata_paths(args.wandb_run)

    current_head = run_git(["rev-parse", "HEAD"])
    current_branch = run_git(["branch", "--show-current"])
    metadata = extract_wandb_metadata(metadata_path)
    training_rows = extract_training_metrics(args.raw_log)
    training_columns = training_metric_columns(training_rows)

    metrics = init_metrics(args, experiment_id, family_id)
    metrics["commit"] = metadata.get("commit") or current_head
    metrics["branch"] = current_branch
    if args.raw_log and args.raw_log.is_file():
        metrics["training_metrics_file"] = TRAINING_METRICS_FILE
        metrics["training_metrics_rows"] = len(training_rows)
        metrics["training_metrics_columns"] = len(training_columns)
    apply_summary(metrics, summary_path)
    update_raw_log_metrics(metrics, args.raw_log)
    if metrics.get("best_validation_accuracy") is None and metrics.get("last_validation_accuracy") is not None:
        metrics["best_validation_accuracy"] = metrics["last_validation_accuracy"]

    if config_src and config_src.is_file():
        metrics["config_hash"] = sha256_file(config_src)
    metrics["config_path"] = "config.yaml"

    planned_files = [
        "metrics.json",
        "config.yaml",
        "notes.md",
        "commit.txt",
        "artifact_paths.md",
        "logs.txt" if args.copy_log else "log_path.txt",
    ]
    if args.raw_log and args.raw_log.is_file():
        planned_files.append(TRAINING_METRICS_FILE)

    warnings: list[str] = []
    if not RUN_RE.match(args.run_id):
        warnings.append("run_id does not match CASA-vN_Eddd_Rddd.")
    if args.experiment_id and experiment_id and not args.run_id.startswith(args.experiment_id):
        warnings.append("experiment_id does not match run_id prefix.")
    if target.exists():
        warnings.append(f"target exists: {target}")
    if args.copy_log and not (args.raw_log and args.raw_log.is_file()):
        warnings.append("--copy-log requested but raw log is missing.")
    if args.raw_log and not args.raw_log.is_file():
        warnings.append("raw log is missing; training_metrics.csv will not be written.")
    elif args.raw_log and not training_rows:
        warnings.append("raw log contains no parseable step metric lines; training_metrics.csv will contain only headers.")
    if args.launch_script and not args.launch_script.is_file():
        warnings.append("launch script path is missing or is not a file.")
    if not (config_src and config_src.is_file()):
        warnings.append("wandb config.yaml missing; would write a TODO placeholder.")

    if args.dry_run:
        preview_keys = [
            "run_id",
            "experiment_id",
            "family_id",
            "staleness_tau",
            "last_global_step",
            "target_total_steps",
            "last_validation_accuracy",
            "best_validation_accuracy",
            "throughput_tokens_per_second",
            "behavior_logprob_available",
            "casa_diagnostics_enabled",
            "casa_projection_enabled",
            "launch_script",
            "training_metrics_file",
            "training_metrics_rows",
            "training_metrics_columns",
        ]
        print("DRY RUN: no files will be written.")
        print(f"target: {target}")
        print("planned_files:")
        for name in planned_files:
            print(f"  - {target / name}")
        print("sources:")
        print(f"  raw_log: {safe_resolve(args.raw_log) or 'null'}")
        print(f"  wandb_run: {safe_resolve(args.wandb_run) or 'null'}")
        print(f"  checkpoint_path: {safe_resolve(args.checkpoint_path) or 'null'}")
        print(f"  launch_script: {safe_resolve(args.launch_script) or 'null'}")
        if args.launch_script and not args.no_update_launch_script_map:
            print(f"  launch_script_map: {safe_resolve(args.launch_script_map) or 'null'}")
        if args.raw_log:
            print("training_metrics:")
            print(f"  rows: {len(training_rows)}")
            print(f"  columns: {len(training_columns)}")
        if warnings:
            print("warnings:")
            for warning in warnings:
                print(f"  - {warning}")
        print("metrics_preview:")
        print(json.dumps({key: metrics.get(key) for key in preview_keys}, indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    if target.exists():
        print(f"Refusing to overwrite existing run folder: {target}", file=sys.stderr)
        print("Use --dry-run for inspection, choose a temporary --output-root, or remove/rename the folder after explicit confirmation.", file=sys.stderr)
        return 2

    target.mkdir(parents=True, exist_ok=False)

    if config_src and config_src.is_file():
        shutil.copyfile(config_src, target / "config.yaml")
    else:
        write_placeholder_config(target, args)

    if args.copy_log and args.raw_log and args.raw_log.is_file():
        shutil.copyfile(args.raw_log, target / "logs.txt")
    else:
        write_text(target / "log_path.txt", f"{safe_resolve(args.raw_log) or 'null'}\n")

    if args.raw_log and args.raw_log.is_file():
        write_training_metrics_csv(target / TRAINING_METRICS_FILE, training_rows)

    write_text(target / "commit.txt", build_commit_text(args, metadata, current_head, current_branch))
    write_text(target / "notes.md", build_notes(args, experiment_id, family_id))
    write_text(target / "artifact_paths.md", build_artifact_paths(args))
    write_text(target / "metrics.json", json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    try:
        update_launch_script_map(args, experiment_id, family_id, metrics)
    except RuntimeError as exc:
        warnings.append(str(exc))

    print(f"Packaged manual run folder: {target}")
    for name in planned_files:
        print(f"  - {target / name}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    return 0


def main() -> int:
    return package(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
