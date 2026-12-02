"""The keys of a run's summary.json (one row of the experiment log), shared by src/train.py and
src/sweep.py so the two writers can never drift apart. No torch import (the sweep stays light).

Order: the contract's experiment-log fields first (unprefixed val_* = best checkpoint), then the
extras: git_dirty, total_steps_planned, select_metric, best_/final_ val and train metrics,
final_step, n_evals, n_episodes.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# compute_metrics keys (src.metrics.METRIC_KEYS; repeated so this module needs no pandas)
SUMMARY_METRICS = ("portfolio_return", "market_return", "excess_return", "sharpe", "max_drawdown",
                   "n_trades", "time_in_market", "action_dist")


def _p(prefix: str) -> tuple[str, ...]:
    return tuple(prefix + k for k in SUMMARY_METRICS)


SUMMARY_KEYS: tuple[str, ...] = (
    "run_id", "config_name", "parent", "group", "change", "algo", "seed", "git_commit", "git_dirty",
    "timestamp", "device", "wall_time_s", "total_steps", "total_steps_planned", "best_step",
    *_p("val_"), "train_last_return", "status", "notes", "select_metric",
    *_p("best_val_"), *_p("final_val_"), "final_step", *_p("best_train_"), *_p("final_train_"),
    "n_evals", "n_episodes",
)


def summary_template(**known) -> dict:
    """Every summary key set to None, then `known` (unknown keys raise KeyError)."""
    out = dict.fromkeys(SUMMARY_KEYS)
    unknown = set(known) - set(out)
    if unknown:
        raise KeyError(f"not summary.json keys: {sorted(unknown)}")
    out.update(known)
    return out


def git_info(root: Path | None = None) -> tuple[str | None, bool | None]:
    """(HEAD commit, dirty?) of the repo at `root` (default: this repo); dirty counts modified
    tracked and untracked, non-ignored files OUTSIDE runs/ (run outputs, some of them tracked,
    are rewritten while a sweep is running and must not mark every run dirty).
    (None, None) if git is unavailable."""
    root = ROOT if root is None else Path(root)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)runs"], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip() != ""
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None
