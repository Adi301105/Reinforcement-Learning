"""Seed-ensemble evaluation on val for walk-forward runs (W6). Evaluation only: no training, and the
eval split is never built.

    .venv/bin/python -m src.ensemble_eval --root runs/wf3 [--configs name ...] [--weights final|best]

For every fold<k>/<name>/ under --root (or only the --configs names): the members are the seed
runs seed*/ whose summary.json has status "ok" and that have the checkpoint (model_final.pt for
--weights final, the default; model.pt for best). The val env is built with make_env(cfg, "val")
from one member's resolved config.yaml, after asserting that it is identical for every member:
the full resolved configs are equal apart from the run-specific keys (top-level seed and
data.normalizer_path) -- so name, data, env, agent and train must all match -- and the
normalizer.json files are equal (and match the train-fitted stats of the env just
built). Any difference raises. One greedy val episode of EnsembleAgent (mean Q) -> compute_metrics.

Writes fold<k>/<name>/ensemble_<weights>/summary.json (config_name, parent, fold, fold_set,
train_start, val_start, val_end, members (seeds), weights, val_* metrics, status) and
val_history.pkl. Rerunning recomputes and overwrites them (the result is deterministic).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import re
from pathlib import Path

import torch
import yaml

from src.agents.ensemble import EnsembleAgent
from src.envs import make_env
from src.metrics import compute_metrics, run_episode
from src.run_summary import fold_fields
from src.splits import get_splits, load_norm_stats
from src.train import _clean, check_no_eval_data, check_split_bounds
from src.utils import relax_warnings

CHECKPOINTS = {"final": "model_final.pt", "best": "model.pt"}


def _seed_of(path: Path) -> int | None:
    m = re.fullmatch(r"seed(\d+)", path.name)
    return int(m.group(1)) if m else None


def members_of(config_dir: Path, weights: str) -> list[tuple[int, Path]]:
    """[(seed, run dir)] of the ok runs with the requested checkpoint, sorted by seed."""
    out = []
    for d in config_dir.iterdir():
        seed = _seed_of(d)
        if seed is None or not d.is_dir():
            continue
        try:
            status = json.loads((d / "summary.json").read_text()).get("status")
        except (OSError, ValueError):
            continue
        if status == "ok" and (d / CHECKPOINTS[weights]).exists():
            out.append((seed, d))
    return sorted(out)


RUN_SPECIFIC_KEYS = ("seed",)              # top-level keys that differ between a config's seeds
RUN_SPECIFIC_DATA_KEYS = ("normalizer_path",)


def _shared_part(cfg: dict) -> dict:
    """The resolved config without its run-specific keys."""
    out = {k: v for k, v in cfg.items() if k not in RUN_SPECIFIC_KEYS}
    out["data"] = {k: v for k, v in cfg.get("data", {}).items() if k not in RUN_SPECIFIC_DATA_KEYS}
    return out


def common_val_config(run_dirs: list[Path]) -> dict:
    """The resolved config of the first member, after checking that every member's val env inputs
    (data except normalizer_path, env, normalizer.json) are identical; ValueError otherwise."""
    cfgs = [yaml.safe_load((d / "config.yaml").read_text()) for d in run_dirs]
    ref = cfgs[0]
    shared = _shared_part(ref)
    for d, c in zip(run_dirs[1:], cfgs[1:]):
        other = _shared_part(c)
        if other != shared:
            keys = sorted(k for k in set(shared) | set(other) if shared.get(k) != other.get(k))
            raise ValueError(f"{d}/config.yaml differs from {run_dirs[0]}/config.yaml in {keys} "
                             f"(beyond seed / data.normalizer_path): not seeds of one config")
    if ref["data"].get("normalize", False):
        stats = [load_norm_stats(d / "normalizer.json") for d in run_dirs]
        for d, s in zip(run_dirs[1:], stats[1:]):
            if s != stats[0]:
                raise ValueError(f"{d}/normalizer.json differs from {run_dirs[0]}/normalizer.json: "
                                 f"normalization differs across seeds")
    return ref


def _check_norm_matches(cfg: dict, run_dir: Path) -> None:
    """The val env's in-process train-fitted stats equal the members' saved normalizer.json."""
    if not cfg["data"].get("normalize", False):
        return
    saved = load_norm_stats(run_dir / "normalizer.json")
    fitted = get_splits(cfg)["train"].attrs["norm_stats"]
    for key in ("mean", "std"):
        if set(saved[key]) != set(fitted[key]) or not all(
                math.isclose(saved[key][f], float(fitted[key][f]), rel_tol=1e-12, abs_tol=1e-15) for f in saved[key]):
            raise ValueError(f"{run_dir}/normalizer.json does not match the train-fitted stats of the val env")


def evaluate_config(config_dir: Path, weights: str = "final", verbose: bool = True) -> dict | None:
    """Ensemble val evaluation of one fold<k>/<name>/ dir; None if it has no member."""
    members = members_of(config_dir, weights)
    if not members:
        if verbose:
            print(f"{config_dir}: no ok run with {CHECKPOINTS[weights]}, skipped", flush=True)
        return None
    run_dirs = [d for _, d in members]
    cfg = common_val_config(run_dirs)
    _check_norm_matches(cfg, run_dirs[0])
    torch.set_num_threads(1)
    val_env = make_env(cfg, "val")
    relax_warnings()
    check_no_eval_data({"val": val_env})
    check_split_bounds({"val": val_env}, cfg)
    agent = EnsembleAgent.from_paths([d / CHECKPOINTS[weights] for d in run_dirs])
    history = run_episode(agent, val_env)
    metrics = compute_metrics(history)
    summary = {"config_name": cfg["name"], "parent": cfg.get("parent"), **fold_fields(cfg),
               "members": [s for s, _ in members], "weights": weights, "status": "ok",
               **{f"val_{k}": v for k, v in metrics.items()}}
    out = config_dir / f"ensemble_{weights}"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(_clean(summary), indent=2, allow_nan=False))
    history.to_pickle(out / "val_history.pkl")
    if verbose:
        print(f"{config_dir}: ensemble_{weights} of seeds {summary['members']}: val excess "
              f"{metrics['excess_return']:+.4f} sharpe {metrics['sharpe']:+.2f} trades {metrics['n_trades']}",
              flush=True)
    return summary


def config_dirs(root: Path, names=None) -> list[Path]:
    """root/fold<k>/<name>/ dirs, in fold then name order."""
    folds = sorted((d for d in Path(root).iterdir() if d.is_dir() and re.fullmatch(r"fold\d+", d.name)),
                   key=lambda d: int(d.name[4:]))
    out = []
    for f in folds:
        for d in sorted(x for x in f.iterdir() if x.is_dir()):
            if names is None or d.name in names:
                out.append(d)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Seed-ensemble (mean Q) val evaluation of walk-forward runs.")
    p.add_argument("--root", required=True, help="e.g. runs/wf3")
    p.add_argument("--configs", nargs="+", default=None, help="config names (default: all)")
    p.add_argument("--weights", choices=sorted(CHECKPOINTS), default="final")
    args = p.parse_args(argv)
    dirs = config_dirs(Path(args.root), args.configs)
    if not dirs:
        p.exit(1, f"error: no fold<k>/<name>/ dirs under {args.root}\n")
    for d in dirs:
        evaluate_config(d, args.weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
