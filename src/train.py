"""Config-driven training entrypoint (issue #1, Implementation).

    .venv/bin/python -m src.train --config configs/<name>.yaml --seed <k> [--out runs] [--overwrite]

One run = one config x one seed, on CPU with one thread. Steps:
1. Build the train and val envs with make_env (before training; see train_dqn on warnings) and
   assert that neither reaches EVAL_START (2026-08-17 UTC), that the train data lies in
   [data.train_start, data.val_start) and the val data in [data.val_start, data.val_end)
   (check_split_bounds; this also covers every walk-forward fold). The eval split is never built.
2. Train DQN (DQNConfig.from_cfg) for cfg.train.total_steps env steps. Every cfg.train.eval_every
   env steps: one greedy val episode (run_episode; the val env starts flat and runs the full
   split) -> compute_metrics.
3. Selection on val by cfg.train.select_metric (default "excess_return"; only the higher-is-better
   metrics in SELECT_METRICS are allowed). A checkpoint must be STRICTLY better than the best so
   far, so the earliest one wins ties. The final weights are evaluated on val as well and are a
   candidate too (step = steps trained); when total_steps is a multiple of eval_every they are
   the last periodic checkpoint, so this changes nothing.
4. Stop early with status "diverged" if a gradient step returns a non-finite loss or mean Q.

Run directory runs/<cfg.name>/seed<k>/:
- config.yaml       fully resolved config (all DQNConfig values except dropout / weight_decay when
                    they are 0, seed, train.select_metric, train.log_every); data.normalizer_path points to this run's normalizer.json,
                    so make_env(cfg, "eval") works from it. The path is relative to the repo
                    root if the run dir is inside the repo (make_env resolves it against the
                    repo root, whatever the CWD), else absolute.
- normalizer.json   train-fitted stats (save_norm_stats); only if data.normalize.
- model.pt          best checkpoint on val (DQNAgent.save; written each time the best improves).
- model_final.pt    the weights at the end of training.
- val_history.pkl   env history DataFrame of the best checkpoint's val episode.
- train_log.csv     ONE CSV, rows sorted by step, a `kind` column says what each row is:
    kind=episode     a training episode ended: episode (0-based index of that episode),
                     episode_return, episode_length, loss / q_or_value_mean (means over the
                     episode's gradient steps), epsilon_or_entropy (epsilon at its end).
    kind=train       every train.log_every env steps: loss / q_or_value_mean (means since the
                     previous train row), epsilon_or_entropy, steps_per_s; episode = number of
                     episodes completed so far.
    kind=eval        periodic greedy val episode: val_portfolio_return, val_market_return,
                     val_excess_return, val_sharpe, val_max_drawdown, val_n_trades,
                     val_time_in_market and val_act_<p> = fraction of steps in position p
                     (one column per cfg.env.positions value, e.g. val_act_-1, val_act_0.5).
    kind=final_eval  the same for the final weights (not written if the run diverged).
  Columns that do not apply to a row are empty.
- summary.json      one row of the experiment log: the contract fields (unprefixed val_* = the
                    best checkpoint), best_val_* and final_val_* (all metrics of both), best_train_*
                    and final_train_* (the same metrics for one greedy episode over the whole train
                    split, see train_split_metrics; null if there is no such checkpoint), best_step,
                    final_step, select_metric, git_commit + git_dirty, total_steps (= steps
                    actually trained) and total_steps_planned; fold / fold_set (walk-forward
                    configs written by src.sweep --folds, else null) and the data dates
                    train_start / val_start / val_end. Non-finite numbers become null.

Walk-forward configs (src/folds.py) are ordinary configs with two extra top-level keys,
fold (1-based) and fold_set, which are copied into config.yaml and summary.json; data.train_years
is used only by the fold expansion and is ignored here.

Status: "ok"; "diverged" (training stopped, summary still written; final_val_* null);
"failed" (any exception: summary.json with the error in notes, then the exception is re-raised,
so the process exits non-zero). No checkpoint selected (every val score non-finite) -> "failed"
with the note "no valid checkpoint selected" (summary still written, CLI exits 1, no model.pt /
val_history.pkl); a run that diverged before its first eval stays "diverged" with that note added.
Train data with filled known gaps (src.splits.KNOWN_GAPS): "filled known gap(s): <ISO hours>" is
appended to notes.
git_dirty counts modified tracked files and untracked, non-ignored files, outside runs/.

Overwrite policy: an existing run directory whose summary.json says "ok" or "diverged" is a
completed run and is never touched unless --overwrite. Any other existing run directory
(no summary.json, or status "failed") is an incomplete run: it is deleted and the run starts
from scratch.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before torch is imported (python -m src.train)

import argparse
import copy
import dataclasses
import datetime as dt
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from src.agents.dqn import DQNAgent, DQNConfig, obs_dim_of, train_dqn
from src.envs import make_env
from src.metrics import METRIC_KEYS, compute_metrics, position_key, run_episode
from src.run_summary import SUMMARY_METRICS, fold_fields, git_info, make_run_id, summary_template
from src.splits import EVAL_START, get_splits, save_norm_stats
from src.utils import set_seed

ROOT = Path(__file__).resolve().parent.parent
SELECT_METRICS = ("excess_return", "portfolio_return", "sharpe")   # higher is better
SCALAR_METRICS = ("portfolio_return", "market_return", "excess_return", "sharpe",
                  "max_drawdown", "n_trades", "time_in_market")
COMPLETED = ("ok", "diverged")
DEFAULT_LOG_EVERY = 1000
LOG_COLUMNS = ["kind", "step", "episode", "episode_return", "loss", "epsilon_or_entropy", "q_or_value_mean",
               "val_portfolio_return", "val_excess_return", "val_sharpe", "val_market_return",
               "val_max_drawdown", "val_n_trades", "val_time_in_market"]
KIND_ORDER = {"episode": 0, "train": 1, "eval": 2, "final_eval": 3}


# --- config ----------------------------------------------------------------------------------

OPTIONAL_AGENT_KEYS = ("dropout", "weight_decay")  # DQNConfig fields omitted from config.yaml when 0.0


def select_metric_of(cfg: dict) -> str:
    metric = cfg.get("train", {}).get("select_metric", "excess_return")
    if metric not in SELECT_METRICS:
        raise ValueError(f"train.select_metric must be one of {SELECT_METRICS} (higher is better), got {metric!r}")
    return metric


def resolve_config(cfg: dict, seed: int, run_dir: Path) -> dict:
    """The fully resolved config written to config.yaml (re-runnable with src.train)."""
    cfg = copy.deepcopy(cfg)
    train = cfg.setdefault("train", {})
    select = select_metric_of(cfg)
    total_steps, eval_every = int(train["total_steps"]), int(train["eval_every"])
    log_every = int(train.get("log_every", DEFAULT_LOG_EVERY))
    if total_steps <= 0 or eval_every <= 0 or log_every <= 0:
        raise ValueError(f"train.total_steps, eval_every and log_every must be > 0, "
                         f"got {total_steps}, {eval_every}, {log_every}")
    dqn = DQNConfig.from_cfg(cfg, seed=seed)  # validates cfg.agent
    agent_in = cfg.get("agent", {})
    fields = {k: v for k, v in dataclasses.asdict(dqn).items() if k not in ("device", "seed")}
    # W9 regularisation keys are written only when set: a default run's config.yaml stays exactly as
    # before they existed, so old and new seeds of one config still pass the ensembles' identical-config
    # check (src.ensemble_eval.common_val_config). Missing keys load as 0.0 (DQNConfig defaults).
    for k in OPTIONAL_AGENT_KEYS:
        if fields[k] == 0.0:
            del fields[k]
    cfg["agent"] = {"algo": "dqn", "n_step": int(agent_in.get("n_step", 1)), **fields}  # incl. double, dueling
    train.update(total_steps=total_steps, eval_every=eval_every, log_every=log_every,
                 device=dqn.device, select_metric=select)
    cfg["seed"] = int(seed)
    if cfg["data"].get("normalize", False):
        cfg["data"]["normalizer_path"] = portable_path(run_dir / "normalizer.json")
    else:
        cfg["data"].pop("normalizer_path", None)
    return cfg


def portable_path(path: Path) -> str:
    """Relative to the repo root if inside it (make_env resolves relative normalizer paths
    against the repo root, so committed runs stay portable), else absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


# --- run directory ---------------------------------------------------------------------------

def run_dir_for(cfg: dict, seed: int, out="runs") -> Path:
    return Path(out) / cfg["name"] / f"seed{int(seed)}"


def existing_status(run_dir: Path) -> str | None:
    """status in run_dir/summary.json, or None if there is none (or it is unreadable)."""
    try:
        return json.loads((run_dir / "summary.json").read_text()).get("status")
    except (OSError, ValueError, AttributeError):
        return None


def prepare_run_dir(run_dir: Path, overwrite: bool) -> None:
    if run_dir.exists():
        status = existing_status(run_dir)
        if status in COMPLETED and not overwrite:
            raise FileExistsError(f"{run_dir} is a completed run (status {status!r}); "
                                  f"pass --overwrite to replace it")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)


def _clean(x):
    """JSON-safe: numpy scalars -> python, non-finite floats -> None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    return x


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(_clean(obj), indent=2, allow_nan=False))


def check_no_eval_data(envs: dict) -> None:
    """Hard rule: no training / selection data at or after EVAL_START (env indexes are naive UTC)."""
    limit = EVAL_START.tz_convert("UTC").tz_localize(None)
    for split, env in envs.items():
        idx = env.unwrapped.df.index
        if not idx.max() < limit:
            raise AssertionError(f"{split} env data reaches the eval period: max {idx.max()} >= {limit}")


def _naive_utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(str(value))
    return ts.tz_convert("UTC").tz_localize(None) if ts.tz is not None else ts


def check_split_bounds(envs: dict, cfg: dict) -> None:
    """Hard rule for every (walk-forward) fold: train data in [train_start, val_start), val data in
    [val_start, val_end), so train ends before val starts. Env indexes are naive UTC."""
    data = cfg["data"]
    bounds = {"train": (_naive_utc(data["train_start"]), _naive_utc(data["val_start"])),
              "val": (_naive_utc(data["val_start"]), _naive_utc(data["val_end"]))}
    for split, env in envs.items():
        lo, hi = bounds[split]
        idx = env.unwrapped.df.index
        if not (idx.min() >= lo and idx.max() < hi):
            raise AssertionError(f"{split} env data [{idx.min()}, {idx.max()}] is not inside [{lo}, {hi})")


# --- metrics helpers -------------------------------------------------------------------------

def flat_metrics(m: dict, positions) -> dict:
    """compute_metrics output -> scalar dict incl. act_<p> fraction columns for every position."""
    out = {k: m[k] for k in SCALAR_METRICS}
    dist = m.get("action_dist") or {}
    for p in positions:
        out[f"act_{position_key(p)}"] = float(dist.get(position_key(p), 0.0))
    return out


assert set(SUMMARY_METRICS) == set(METRIC_KEYS), "src.run_summary.SUMMARY_METRICS out of sync with METRIC_KEYS"


def prefixed(m: dict | None, prefix: str) -> dict:
    keys = SCALAR_METRICS + ("action_dist",)
    return {f"{prefix}{k}": (None if m is None else m[k]) for k in keys}


class BestTracker:
    """Best checkpoint on val: strictly better select_metric wins (earliest wins ties).
    On improvement, the agent is saved to model.pt and its val history kept in memory."""

    def __init__(self, metric: str, run_dir: Path):
        self.metric, self.run_dir = metric, run_dir
        self.step: int | None = None
        self.metrics: dict | None = None
        self.history: pd.DataFrame | None = None

    def offer(self, step: int, metrics: dict, history: pd.DataFrame, agent: DQNAgent) -> bool:
        score = metrics[self.metric]
        if not math.isfinite(score):
            return False
        if self.metrics is not None and not score > self.metrics[self.metric]:
            return False
        self.step, self.metrics, self.history = int(step), metrics, history
        agent.save(self.run_dir / "model.pt")
        return True


def build_train_log(logs: dict, agent: DQNAgent, positions, final: tuple[int, dict] | None) -> pd.DataFrame:
    rows = []
    ep_steps = [e["step"] for e in logs["episodes"]]
    for e in logs["episodes"]:
        rows.append({"kind": "episode", "step": e["step"], "episode": e["episode"],
                     "episode_return": e["episode_return"], "episode_length": e["episode_length"],
                     "loss": e["loss"], "epsilon_or_entropy": e["epsilon"], "q_or_value_mean": e["q_mean"]})
    for t in logs["train"]:
        rows.append({"kind": "train", "step": t["step"], "episode": t["episodes"], "loss": t["loss"],
                     "epsilon_or_entropy": t["epsilon"], "q_or_value_mean": t["q_mean"],
                     "steps_per_s": t["steps_per_s"]})
    evals = [("eval", ev["step"], {k: v for k, v in ev.items() if k != "step"}) for ev in logs["evals"]]
    if final is not None:
        evals.append(("final_eval", final[0], flat_metrics(final[1], positions)))
    for kind, step, m in evals:
        rows.append({"kind": kind, "step": step, "episode": int(np.searchsorted(ep_steps, step, side="right")),
                     "epsilon_or_entropy": agent.epsilon(step), **{f"val_{k}": v for k, v in m.items()}})
    act_cols = [f"val_act_{position_key(p)}" for p in positions]
    columns = LOG_COLUMNS + act_cols + ["episode_length", "steps_per_s"]
    df = pd.DataFrame(rows, columns=columns)
    df["_order"] = df["kind"].map(KIND_ORDER)
    df = df.sort_values(["step", "_order"], kind="stable").drop(columns="_order").reset_index(drop=True)
    for col in ("step", "episode", "episode_length", "val_n_trades"):
        df[col] = df[col].astype("Int64")
    return df


def train_split_metrics(agent, cfg: dict, seed: int) -> dict:
    """compute_metrics of one greedy episode over the WHOLE train split.

    Deterministic and full length, unlike the training env: a dedicated train env is built from
    a cfg copy with env.max_episode_duration = "max" (so it starts at the first train candle),
    and set_seed(seed) is called right before the episode, so the library's random initial
    position (drawn from the global np.random) is the same for the best and final weights and
    across reruns."""
    eval_cfg = {**cfg, "env": {**cfg["env"], "max_episode_duration": "max"}}
    env = make_env(eval_cfg, "train")
    check_no_eval_data({"train": env})
    check_split_bounds({"train": env}, cfg)
    set_seed(seed)
    return compute_metrics(run_episode(agent, env))


def warn_train_years_without_fold(cfg: dict) -> None:
    """data.train_years is used only by the walk-forward fold expansion (src.sweep --folds); a
    plain run keeps data.train_start, so say so if the key asks for something else."""
    years = (cfg.get("data") or {}).get("train_years", 1)
    if cfg.get("fold") is None and years != 1:
        print(f"warning: {cfg.get('name')}: data.train_years = {years!r} is used only with src.sweep --folds; "
              f"this non-fold run keeps data.train_start = {cfg['data'].get('train_start')}",
              file=sys.stderr, flush=True)


# --- the run ---------------------------------------------------------------------------------

def run(cfg: dict, seed: int, out="runs", overwrite: bool = False, verbose: bool = True) -> dict:
    """Train one config x seed and write its run directory; returns the summary dict."""
    seed = int(seed)
    run_dir = run_dir_for(cfg, seed, out)
    prepare_run_dir(run_dir, overwrite)
    t0 = time.perf_counter()
    commit, dirty = git_info()
    agent_cfg = cfg.get("agent", {})
    warn_train_years_without_fold(cfg)
    folds_ = fold_fields(cfg)
    summary: dict[str, Any] = summary_template(
        run_id=make_run_id(cfg["name"], seed, folds_["fold"], folds_["fold_set"]), config_name=cfg["name"], parent=cfg.get("parent"),
        group=cfg.get("group"), change=cfg.get("change"), algo=agent_cfg.get("algo", "dqn"),
        seed=seed, git_commit=commit, git_dirty=dirty,
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        device=cfg.get("train", {}).get("device", "cpu"),
        total_steps=0, total_steps_planned=cfg.get("train", {}).get("total_steps"),
        status="failed", notes="", select_metric=cfg.get("train", {}).get("select_metric", "excess_return"),
        n_evals=0, n_episodes=0, **folds_)
    try:
        resolved = resolve_config(cfg, seed, run_dir)
        summary.update(select_metric=resolved["train"]["select_metric"], device=resolved["train"]["device"],
                       total_steps_planned=resolved["train"]["total_steps"])
        (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
        tcfg, positions = resolved["train"], list(resolved["env"]["positions"])

        torch.set_num_threads(1)
        set_seed(seed)
        train_env, val_env = make_env(resolved, "train"), make_env(resolved, "val")
        check_no_eval_data({"train": train_env, "val": val_env})
        check_split_bounds({"train": train_env, "val": val_env}, resolved)
        if resolved["data"].get("normalize", False):
            stats = get_splits(resolved)["train"].attrs["norm_stats"]
            save_norm_stats(stats, run_dir / "normalizer.json")
        filled_hours = get_splits(resolved)["train"].attrs.get("filled_hours", [])

        agent = DQNAgent(obs_dim_of(train_env.observation_space), train_env.action_space.n,
                         DQNConfig.from_cfg(resolved, seed=seed), obs_shape=train_env.observation_space.shape)
        tracker = BestTracker(tcfg["select_metric"], run_dir)
        last: dict[str, Any] = {}

        def evaluate(a: DQNAgent) -> dict:
            hist = run_episode(a, val_env)
            last["history"], last["metrics"] = hist, compute_metrics(hist)
            return flat_metrics(last["metrics"], positions)

        def on_eval(step: int, result: dict, a: DQNAgent) -> None:
            improved = tracker.offer(step, last["metrics"], last["history"], a)
            if verbose:
                m = last["metrics"]
                print(f"[{summary['run_id']}] step {step:>8d} eps {a.epsilon():.3f}  val excess "
                      f"{m['excess_return']:+.4f} port {m['portfolio_return']:+.4f} sharpe {m['sharpe']:+.2f} "
                      f"trades {m['n_trades']}{'  *best*' if improved else ''}", flush=True)

        logs = train_dqn(agent, train_env, tcfg["total_steps"], seed=seed, log_every=tcfg["log_every"],
                         eval_fn=evaluate, eval_every=tcfg["eval_every"], on_eval=on_eval,
                         stop_on_nonfinite=True)
        agent.save(run_dir / "model_final.pt")
        steps_done = logs["steps_done"]

        final = None
        if logs["stopped"] is not None:
            status, notes = "diverged", logs["stopped"]["reason"]
        else:
            status, notes = "ok", ""
            evaluate(agent)
            final = (steps_done, last["metrics"])
            tracker.offer(steps_done, last["metrics"], last["history"], agent)
        if tracker.step is None:
            no_ckpt = "no valid checkpoint selected (no finite val " + tcfg["select_metric"] + ")"
            if status == "diverged":
                notes = f"{notes}; {no_ckpt}"
            else:
                status, notes = "failed", no_ckpt
        if tracker.history is not None:
            tracker.history.to_pickle(run_dir / "val_history.pkl")
        build_train_log(logs, agent, positions, final).to_csv(run_dir / "train_log.csv", index=False)

        # Greedy evaluation on the TRAIN split (overfitting check), after training so that
        # training itself is unchanged; see train_split_metrics.
        best_train = (train_split_metrics(DQNAgent.load(run_dir / "model.pt"), resolved, seed)
                      if tracker.step is not None else None)
        final_train = train_split_metrics(agent, resolved, seed) if final else None

        summary.update(
            **prefixed(best_train, "best_train_"), **prefixed(final_train, "final_train_"),
            total_steps=steps_done, best_step=tracker.step, **prefixed(tracker.metrics, "val_"),
            **prefixed(tracker.metrics, "best_val_"), **prefixed(final[1] if final else None, "final_val_"),
            final_step=final[0] if final else None,
            train_last_return=logs["episodes"][-1]["episode_return"] if logs["episodes"] else None,
            n_evals=len(logs["evals"]), n_episodes=len(logs["episodes"]), status=status, notes=notes,
            wall_time_s=time.perf_counter() - t0)
        if filled_hours:
            note = "filled known gap(s): " + ", ".join(filled_hours)
            summary["notes"] = f"{summary['notes']}; {note}" if summary["notes"] else note
    except Exception as exc:
        summary.update(status="failed", notes=f"{type(exc).__name__}: {exc}", wall_time_s=time.perf_counter() - t0)
        write_json(summary, run_dir / "summary.json")
        raise
    write_json(summary, run_dir / "summary.json")
    if verbose:
        print(f"[{summary['run_id']}] {status}: best step {summary['best_step']}, best val "
              f"{summary['select_metric']} {summary['val_' + summary['select_metric']]}, "
              f"{summary['wall_time_s']:.0f} s -> {run_dir}", flush=True)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", default="runs", help="root of the run directories (default: runs)")
    parser.add_argument("--overwrite", action="store_true", help="replace a completed run directory")
    parser.add_argument("--quiet", action="store_true", help="no progress output")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    try:
        summary = run(cfg, args.seed, out=args.out, overwrite=args.overwrite, verbose=not args.quiet)
    except FileExistsError as exc:
        parser.exit(1, f"error: {exc}\n")
    if summary["status"] == "failed":
        parser.exit(1, f"error: run failed: {summary['notes']}\n")


if __name__ == "__main__":
    main()
