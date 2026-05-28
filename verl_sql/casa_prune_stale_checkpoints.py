#!/usr/bin/env python3
"""
Prune VERL stale-training checkpoints into a mixed retention layout.

Default behavior is dry-run:
  - keep the latest N global_step_* directories as full-resume checkpoints
  - keep any explicitly anchored steps as full-resume checkpoints
  - convert older non-anchor checkpoints to model-only checkpoints by removing:
      actor/optim_world_size_*.pt
      actor/extra_state_world_size_*.pt
      staledata/

Model-only checkpoints keep:
  actor/model_world_size_*.pt
  actor/fsdp_config.json
  actor/huggingface/
  data.pt

Use --apply to actually delete files/directories.
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StepDir:
    step: int
    path: Path


def human_bytes(num_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f}{unit}" if unit != "B" else f"{int(size)}B"
        size /= 1024.0
    return f"{num_bytes}B"


def path_size(path: Path) -> int:
    if not path.exists() and not path.is_symlink():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.lstat().st_size
        except FileNotFoundError:
            return 0
    total = 0
    for child in path.rglob("*"):
        try:
            total += child.lstat().st_size
        except FileNotFoundError:
            continue
    return total


def parse_step_name(name: str) -> int | None:
    prefix = "global_step_"
    if not name.startswith(prefix):
        return None
    raw = name[len(prefix) :]
    if not raw.isdigit():
        return None
    return int(raw)


def parse_keep_step(raw: str) -> int:
    parsed = parse_step_name(raw)
    if parsed is not None:
        return parsed
    if raw.isdigit():
        return int(raw)
    raise argparse.ArgumentTypeError(f"invalid step {raw!r}; use 210 or global_step_210")


def find_steps(root: Path) -> list[StepDir]:
    steps: list[StepDir] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        step = parse_step_name(child.name)
        if step is not None:
            steps.append(StepDir(step=step, path=child))
    return sorted(steps, key=lambda item: item.step)


def deletion_targets(step_dir: Path) -> list[Path]:
    actor_dir = step_dir / "actor"
    targets: list[Path] = []
    targets.extend(sorted(actor_dir.glob("optim_world_size_*_rank_*.pt")))
    targets.extend(sorted(actor_dir.glob("extra_state_world_size_*_rank_*.pt")))
    stale_dir = step_dir / "staledata"
    if stale_dir.exists():
        targets.append(stale_dir)
    return targets


def has_model_shards(step_dir: Path) -> bool:
    return any((step_dir / "actor").glob("model_world_size_*_rank_*.pt"))


def remove_target(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def plan_root(root: Path, keep_last_full: int, keep_full_steps: set[int]) -> tuple[list[StepDir], set[int]]:
    steps = find_steps(root)
    latest_full = {item.step for item in steps[-keep_last_full:]} if keep_last_full > 0 else set()
    full_steps = latest_full | keep_full_steps
    return steps, full_steps


def prune_root(root: Path, keep_last_full: int, keep_full_steps: set[int], apply: bool) -> int:
    steps, full_steps = plan_root(root, keep_last_full, keep_full_steps)
    if not steps:
        print(f"[WARN] no global_step_* directories found under {root}")
        return 0

    print(f"\nRoot: {root}")
    print(f"Policy: keep_last_full={keep_last_full}, explicit_full_steps={sorted(keep_full_steps)}")
    print(f"Full-resume steps: {sorted(step for step in full_steps if any(s.step == step for s in steps))}")

    total_reclaimable = 0
    for item in steps:
        mode = "FULL" if item.step in full_steps else "MODEL_ONLY"
        if mode == "FULL":
            print(f"  keep full      global_step_{item.step}")
            continue

        if not has_model_shards(item.path):
            print(f"  [WARN] skip     global_step_{item.step}: no actor/model_world_size_* shards found")
            continue

        targets = deletion_targets(item.path)
        reclaimable = sum(path_size(target) for target in targets)
        total_reclaimable += reclaimable
        print(f"  model-only     global_step_{item.step}: reclaim {human_bytes(reclaimable)}")

        for target in targets:
            print(f"    {'delete' if apply else 'would delete'} {target}")
            if apply:
                remove_target(target)

    action = "Reclaimed" if apply else "Reclaimable"
    print(f"{action}: {human_bytes(total_reclaimable)}")
    return total_reclaimable


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert older VERL stale checkpoints to model-only while keeping recent/anchor checkpoints full."
    )
    parser.add_argument("roots", nargs="+", type=Path, help="Run checkpoint root(s) containing global_step_* dirs.")
    parser.add_argument(
        "--keep-last-full",
        type=int,
        default=3,
        help="Keep the latest N global_step_* dirs as full-resume checkpoints. Default: 3.",
    )
    parser.add_argument(
        "--keep-full-step",
        action="append",
        default=[],
        type=parse_keep_step,
        help="Also keep this step full. Repeatable. Accepts 210 or global_step_210.",
    )
    parser.add_argument("--apply", action="store_true", help="Actually delete files. Omit for dry-run.")
    args = parser.parse_args()

    if args.keep_last_full < 0:
        parser.error("--keep-last-full must be >= 0")

    total = 0
    keep_full_steps = set(args.keep_full_step)
    for root in args.roots:
        root = root.expanduser().resolve()
        if not root.is_dir():
            print(f"[WARN] skip missing/non-directory root: {root}")
            continue
        total += prune_root(root, args.keep_last_full, keep_full_steps, args.apply)

    print(f"\nTotal {'reclaimed' if args.apply else 'reclaimable'}: {human_bytes(total)}")
    if not args.apply:
        print("Dry-run only. Re-run with --apply to delete the listed optimizer/extra/staledata files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
