"""Final-agent training: every seed of one config on the year before the eval period, final weights only.

    .venv/bin/python -m src.final --config configs/<name>.yaml --seeds 0 1 2 3 4
                                  [--out runs/final] [--total-steps N] [--overwrite] [--workers K]

(Final-confirmation protocol, results/hypotheses.md.) Per seed: train on [EVAL_START - train_years
years, EVAL_START) = [2025-08-17, 2026-08-17) for the default data.train_years = 1 (the same
calendar-year rule as the walk-forward folds, src/folds.py), with NO val split and NO checkpoint
selection: a fixed train.total_steps (or --total-steps) and the final weights only.

The train frame (build_train_frame) is built here, not by src.splits.get_splits: get_splits needs a
val window after train that ends <= EVAL_START, so it can never return a train frame that ends AT
EVAL_START. build_train_frame repeats get_splits' train-frame recipe with the same public pieces
(splits._load_raw, so tests can monkeypatch it; the feature warm-up max(splits.WARMUP,
features.warmup_hours); features.build_features; validate_hourly; z-score fitted on the train rows
with pandas mean / std, std == 0 -> 1; then the optional data.clip), and tests/test_final.py checks
that, for a config with a val window, build_train_frame(data, train_start, val_start) equals
get_splits(cfg)["train"] exactly (values, index, norm stats) for every feature set, with and without
clip. Nothing at or after EVAL_START is requested from the loader (the range ends at EVAL_START) and
the loaded / built frames are asserted to end before it. The training env (make_train_env) is built with the same arguments as
src.envs.make_env(cfg, "train") (checked by a test), only from this frame.

data.clip (optional, as in src.splits): validated with splits.check_clip before any data is loaded
(invalid value, or clip without normalize -> ValueError); the z-scored feature columns of the train
frame are then clipped to [-clip, clip] with the same pandas operation as splits._build_splits.
normalizer.json keeps the stats of the UNCLIPPED train features (as get_splits' norm_stats), and
data.clip is kept in the saved config.yaml, so make_env(cfg, "eval") (src.envs._eval_frame) clips the
eval frame identically after normalising it with normalizer.json.

Run directory <out>/<cfg.name>/seed<s>/:
- config.yaml      resolved config (train.resolve_config, minus train.eval_every / select_metric,
                   which do not apply) plus a `final` block {train_start, train_end, note}.
                   data.normalizer_path = this seed's normalizer.json (repo-relative if inside the
                   repo, like src.train). data.train_start = the real final train start;
                   data.val_start / val_end are NOMINAL (the last day before EVAL_START): they only
                   exist so that make_env(cfg, "eval") can call get_splits(..., include_eval=True),
                   which needs a valid train / val layout. They are never trained or selected on, and
                   the eval frame does not depend on them (the raw load starts at train_start -
                   warm-up and ends at EVAL_END whatever val_start / val_end are; tested).
- normalizer.json  z-score stats fitted on the final train year (identical for every seed of a
                   config: same data; checked against the sibling seeds).
- model_final.pt   the weights at the end of training (DQNAgent.save).
- train_log.csv    train.build_train_log rows (kind = episode / train; no eval rows).
- summary.json     status ("ok" / "diverged" / "failed"), git commit + dirty flag, steps, timing,
                   train dates, sha256 of normalizer.json and model_final.pt, and final_train_*:
                   compute_metrics of one greedy, full-length episode over the final train year
                   (set_seed(seed) first, as train.train_split_metrics).

Clean tree: training refuses a git tree that is dirty outside runs/ and eval/ (src.run_eval.tree_state)
unless --allow-dirty (tests / dev; recorded in summary.json); src.run_eval refuses dirty members.
Relative --config / --out paths are resolved against the repo root, not the CWD. config.yaml,
normalizer.json and summary.json are written atomically (temp file + os.replace).

Idempotent like src.sweep: a seed whose summary.json says "ok" or "diverged" is skipped unless
--overwrite; any other existing seed directory is incomplete and is redone from scratch.
--workers K > 1 trains the seeds in K parallel subprocesses (python -m src.final ... --seeds <s>,
OMP_NUM_THREADS=1); the parent builds the train frame first (warms the data cache) and checks that
all seeds share one normalizer only after every worker has finished.

load_final_ensemble(root, config, seeds, mode) -> (agent, cfg) loads the members' final weights as a
VoteEnsembleAgent / MeanQEnsembleAgent after checking that every member finished "ok" and that all
resolved configs (except seed / data.normalizer_path) and normalizer.json stats are identical.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # before torch is imported (python -m src.final)

import argparse
import concurrent.futures
import datetime as dt
import functools
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import pandas as pd
import torch
import yaml

from src import envs, features, splits, train
from src.agents.dqn import DQNAgent, DQNConfig, obs_dim_of, train_dqn
from src.agents.ensemble import ENSEMBLE_CLASSES, MeanQEnsembleAgent, VoteEnsembleAgent  # noqa: F401
from src.folds import train_years_of
from src.metrics import compute_metrics, run_episode
from src.run_eval import tree_state
from src.splits import EVAL_START, load_norm_stats, save_norm_stats, validate_hourly
from src.utils import set_seed

ROOT = train.ROOT
DEFAULT_OUT = "runs/final"
NOMINAL_VAL = pd.Timedelta(days=1)  # nominal val window in the saved config: [EVAL_START - 1 day, EVAL_START)
FINAL_NOTE = ("final training on [final.train_start, final.train_end) with no val split and no checkpoint "
              "selection (final weights only); data.val_start / data.val_end are nominal, only so that "
              "make_env(cfg, 'eval') can build its frame")


# --- helpers --------------------------------------------------------------------------------

def _naive(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.tz_convert("UTC").tz_localize(None)


def _date_str(ts: pd.Timestamp) -> str:
    return ts.date().isoformat() if ts == ts.normalize() else ts.isoformat()


def final_train_dates(cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[EVAL_START - data.train_years calendar years, EVAL_START): [2025-08-17, 2026-08-17) by default."""
    return EVAL_START - pd.DateOffset(years=train_years_of(cfg)), EVAL_START


# --- the train-only frame -------------------------------------------------------------------

def build_train_frame(data_cfg: dict, start, end) -> pd.DataFrame:
    """get_splits' train frame for train data [start, end), without a val split; end <= EVAL_START.

    Same steps as src.splits._build_splits for its "train" part: raw from start - warm-up (loaded
    only up to `end`), build_features, slice, validate_hourly, filled_hours in attrs, and (if
    data.normalize) the z-score fitted on these rows, stats in attrs["norm_stats"], then (if data.clip)
    the feature columns clipped to [-clip, clip] (the stats stay those of the unclipped rows).
    Invalid clip -> ValueError before any data is loaded (splits.check_clip).
    """
    start, end = splits._utc(start), splits._utc(end)
    if end > EVAL_START:
        raise ValueError(f"train end {end} is after EVAL_START {EVAL_START}")
    if start >= end:
        raise ValueError(f"train start {start} must be before train end {end}")
    clip = splits.check_clip(data_cfg)  # before any data is loaded
    feature_set = data_cfg.get("feature_set", "default")
    names = features.feature_columns(feature_set)
    warmup = max(splits.WARMUP, pd.Timedelta(hours=features.warmup_hours(feature_set)))
    load_start = start - warmup

    raw = splits._load_raw(load_start, end)
    if len(raw) and not raw.index.max() < end:
        raise AssertionError(f"loader returned data up to {raw.index.max()}, at or after the train end {end}")
    filled = [pd.Timestamp(t) for t in raw.attrs.get("filled_hours", [])]
    raw = raw.loc[(raw.index >= load_start) & (raw.index < end)]
    df = features.build_features(raw, feature_set)

    part = df.loc[(df.index >= start) & (df.index < end)].copy()
    validate_hourly(part, start, end, "train")
    part.attrs.pop("filled_hours", None)
    part.attrs["filled_hours"] = [t.isoformat() for t in filled]
    assert part.index.max() < EVAL_START, "train data reaches the eval period"
    if data_cfg.get("normalize", False):
        mean = part[names].mean()
        std = part[names].std().replace(0.0, 1.0)
        part[names] = (part[names] - mean) / std
        part.attrs["norm_stats"] = {"mean": mean.to_dict(), "std": std.to_dict()}
    if clip is not None:  # after the z-score, as splits._build_splits; norm_stats stay unclipped
        part[names] = part[names].clip(-clip, clip)
    return part


@functools.lru_cache(maxsize=4)
def _cached_frame(key: str) -> pd.DataFrame:
    k = json.loads(key)
    return build_train_frame(k["data"], k["start"], k["end"])


def final_train_frame(cfg: dict) -> pd.DataFrame:
    """The final train frame of a resolved final config (cfg["final"] dates); cached per data config."""
    data = {k: v for k, v in cfg["data"].items() if k != "normalizer_path"}
    key = json.dumps({"data": data, "start": cfg["final"]["train_start"], "end": cfg["final"]["train_end"]},
                     sort_keys=True, default=str)
    frame = _cached_frame(key)
    out = frame.copy()
    out.attrs = json.loads(json.dumps(frame.attrs))  # deep copy of the stats / filled hours
    return out


def make_train_env(cfg: dict, frame: pd.DataFrame, full_length: bool = False) -> gym.Env:
    """The TradingEnv src.envs.make_env(cfg, "train") would build, but over `frame`.

    full_length: max_episode_duration "max" (one deterministic episode from the first candle, for
    the train metrics), else cfg.env.max_episode_duration as make_env's train split.
    """
    env_cfg = cfg["env"]
    if env_cfg["reward"] not in envs.REWARDS:
        raise ValueError(f"unknown reward {env_cfg['reward']!r}, expected one of {list(envs.REWARDS)}")
    max_duration = "max" if full_length else env_cfg.get("max_episode_duration", "max")
    return gym.make(
        "TradingEnv",
        name="BTCUSD",
        df=envs.prepare_env_data(frame),
        positions=list(env_cfg["positions"]),
        trading_fees=float(env_cfg["trading_fees"]),
        borrow_interest_rate=float(env_cfg["borrow_interest_rate"]),
        reward_function=envs.REWARDS[env_cfg["reward"]],
        windows=env_cfg.get("windows"),
        max_episode_duration=max_duration if max_duration in (None, "max") else int(max_duration),
        verbose=0,
    )


def check_train_env(env: gym.Env, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Hard rule: the env's data lies in [start, end) and before EVAL_START (env indexes are naive UTC)."""
    train.check_no_eval_data({"train": env})
    idx = env.unwrapped.df.index
    lo, hi = _naive(start), _naive(end)
    if not (idx.min() >= lo and idx.max() < hi):
        raise AssertionError(f"train env data [{idx.min()}, {idx.max()}] is not inside [{lo}, {hi})")


# --- config / run directory ------------------------------------------------------------------

def resolve_final_config(cfg: dict, seed: int, run_dir: Path) -> dict:
    """train.resolve_config + the final dates (see the module docstring); data.clip is kept."""
    splits.check_clip(cfg["data"])
    cfg = {**cfg, "train": dict(cfg.get("train", {}))}
    cfg["train"].setdefault("eval_every", cfg["train"].get("total_steps", 1))  # unused; resolve_config wants it
    resolved = train.resolve_config(cfg, seed, run_dir)
    for k in ("eval_every", "select_metric"):
        resolved["train"].pop(k, None)
    start, end = final_train_dates(cfg)
    resolved["data"].update(train_start=_date_str(start), val_start=_date_str(end - NOMINAL_VAL),
                            val_end=_date_str(end))
    resolved["final"] = {"train_start": _date_str(start), "train_end": _date_str(end), "note": FINAL_NOTE}
    return resolved


def atomic_write_text(path, text: str) -> None:
    """Write via a temp file in the same directory + os.replace (readers never see a partial file)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json_atomic(obj, path) -> None:
    atomic_write_text(path, json.dumps(train._clean(obj), indent=2, allow_nan=False))


def save_norm_stats_atomic(stats: dict, path) -> None:
    """save_norm_stats (validates) to a temp file, then os.replace."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    save_norm_stats(stats, tmp)
    os.replace(tmp, path)


def resolve_repo_path(path) -> Path:
    """A relative CLI path is relative to the repo root, not the CWD; absolute paths are kept."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_dir(out, name: str, seed: int) -> Path:
    return Path(out) / name / f"seed{int(seed)}"


def check_shared_normalizer(config_dir: Path, seeds=None) -> dict | None:
    """All seed*/normalizer.json under config_dir (or only `seeds`) hold identical stats; returns them."""
    paths = (sorted(Path(config_dir).glob("seed*/normalizer.json")) if seeds is None
             else [Path(config_dir) / f"seed{int(s)}" / "normalizer.json" for s in seeds])
    paths = [p for p in paths if p.exists()]
    if not paths:
        return None
    ref = load_norm_stats(paths[0])
    for p in paths[1:]:
        if load_norm_stats(p) != ref:
            raise ValueError(f"{p} differs from {paths[0]}: the seeds of one config must share the "
                             f"normalizer fitted on the same final train year")
    return ref


def run_final_seed(cfg: dict, seed: int, out=DEFAULT_OUT, overwrite: bool = False, verbose: bool = True,
                   allow_dirty: bool = False) -> dict:
    """Train one seed of the final agent and write its run directory; returns the summary dict.

    git_commit / git_dirty come from src.run_eval.tree_state (dirty = changes outside runs/ and
    eval/). main() refuses a dirty tree unless --allow-dirty; allow_dirty is recorded in summary.json.
    Does not compare normalizer.json with sibling seeds (they may be written concurrently): main()
    runs check_shared_normalizer once every seed has finished.
    """
    seed = int(seed)
    run_dir = seed_dir(out, cfg["name"], seed)
    train.prepare_run_dir(run_dir, overwrite)
    t0 = time.perf_counter()
    commit, dirty = tree_state()
    start, end = final_train_dates(cfg)
    summary: dict[str, Any] = {
        "run_id": f"{cfg['name']}_final_seed{seed}", "config_name": cfg["name"], "seed": seed,
        "status": "failed", "notes": "", "git_commit": commit, "git_dirty": dirty,
        "allow_dirty": bool(allow_dirty), "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "device": cfg.get("train", {}).get("device", "cpu"), "wall_time_s": None,
        "total_steps": 0, "total_steps_planned": cfg.get("train", {}).get("total_steps"),
        "train_start": _date_str(start), "train_end": _date_str(end), "n_train_candles": None,
        "n_episodes": 0, "train_last_return": None, "normalizer_sha256": None, "model_final_sha256": None,
        **train.prefixed(None, "final_train_"),
    }
    try:
        resolved = resolve_final_config(cfg, seed, run_dir)
        atomic_write_text(run_dir / "config.yaml", yaml.safe_dump(resolved, sort_keys=False))
        tcfg, positions = resolved["train"], list(resolved["env"]["positions"])
        summary.update(device=tcfg["device"], total_steps_planned=tcfg["total_steps"])

        frame = final_train_frame(resolved)
        if resolved["data"].get("normalize", False):
            save_norm_stats_atomic(frame.attrs["norm_stats"], run_dir / "normalizer.json")
            summary["normalizer_sha256"] = sha256_of(run_dir / "normalizer.json")

        torch.set_num_threads(1)
        set_seed(seed)
        env = make_train_env(resolved, frame)
        check_train_env(env, start, end)
        summary["n_train_candles"] = len(frame)
        agent = DQNAgent(obs_dim_of(env.observation_space), env.action_space.n,
                         DQNConfig.from_cfg(resolved, seed=seed), obs_shape=env.observation_space.shape)
        if verbose:
            print(f"[{summary['run_id']}] training {tcfg['total_steps']} steps on {frame.index.min()} .. "
                  f"{frame.index.max()} ({len(frame)} candles)", flush=True)
        logs = train_dqn(agent, env, tcfg["total_steps"], seed=seed, log_every=tcfg["log_every"],
                         stop_on_nonfinite=True, verbose=verbose)
        agent.save(run_dir / "model_final.pt")
        if logs["stopped"] is not None:
            status, notes = "diverged", logs["stopped"]["reason"]
        else:
            status, notes = "ok", ""
        train.build_train_log(logs, agent, positions, None).to_csv(run_dir / "train_log.csv", index=False)

        final_train = None
        if status == "ok":
            full_env = make_train_env(resolved, frame, full_length=True)
            check_train_env(full_env, start, end)
            set_seed(seed)
            final_train = compute_metrics(run_episode(agent, full_env))
        filled = frame.attrs.get("filled_hours", [])
        if filled:
            note = "filled known gap(s): " + ", ".join(filled)
            notes = f"{notes}; {note}" if notes else note
        summary.update(
            status=status, notes=notes, total_steps=logs["steps_done"], n_episodes=len(logs["episodes"]),
            train_last_return=logs["episodes"][-1]["episode_return"] if logs["episodes"] else None,
            model_final_sha256=sha256_of(run_dir / "model_final.pt"),
            **train.prefixed(final_train, "final_train_"), wall_time_s=time.perf_counter() - t0)
    except Exception as exc:
        summary.update(status="failed", notes=f"{type(exc).__name__}: {exc}", wall_time_s=time.perf_counter() - t0)
        write_json_atomic(summary, run_dir / "summary.json")
        raise
    write_json_atomic(summary, run_dir / "summary.json")
    if verbose:
        ex = summary["final_train_excess_return"]
        print(f"[{summary['run_id']}] {summary['status']}: {summary['total_steps']} steps, final-weights train "
              f"excess {ex if ex is None else f'{ex:+.4f}'}, {summary['wall_time_s']:.0f} s -> {run_dir}", flush=True)
    return summary


# --- the final ensemble ----------------------------------------------------------------------

def config_name_of(config) -> str:
    """'name', 'configs/name.yaml' or '<root>/name' -> 'name'."""
    p = Path(str(config))
    return p.stem if p.suffix in (".yaml", ".yml") else p.name


def member_dirs(root, config, seeds) -> list[Path]:
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("no seeds given")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds {seeds}")
    return [seed_dir(root, config_name_of(config), s) for s in seeds]


def load_final_ensemble(root, config, seeds, mode: str, device: str = "cpu"):
    """(ensemble agent over the members' model_final.pt, resolved cfg for make_env(cfg, "eval")).

    Checks: every member's summary.json says "ok" with git_dirty false, and it is a final run (config has `final`);
    configs identical except seed / data.normalizer_path; normalizer.json stats identical
    (src.ensemble_eval.common_val_config, so data.clip too); each member's normalizer_path is its own
    normalizer.json; a valid data.clip (if set; make_env(cfg, "eval") then clips the eval frame). The
    returned cfg is the first member's (its normalizer_path is a member's file).
    """
    from src.ensemble_eval import common_val_config

    if mode not in ENSEMBLE_CLASSES:
        raise ValueError(f"unknown ensemble mode {mode!r}; expected one of {sorted(ENSEMBLE_CLASSES)}")
    dirs = member_dirs(root, config, seeds)
    for d in dirs:
        status = train.existing_status(d)
        if status != "ok":
            raise ValueError(f"{d}: final run status is {status!r}, not 'ok' (missing, failed or diverged)")
        member = json.loads((d / "summary.json").read_text())
        if member.get("git_dirty") is not False:
            raise ValueError(f"{d}: trained from a dirty (or unknown) git tree (git_dirty = "
                             f"{member.get('git_dirty')!r}, commit {member.get('git_commit')}): its code is not a "
                             f"commit. Retrain it from a clean tree before the final evaluation")
        if not (d / "model_final.pt").exists():
            raise FileNotFoundError(f"{d}/model_final.pt is missing")
        mcfg = yaml.safe_load((d / "config.yaml").read_text())
        if "final" not in mcfg:
            raise ValueError(f"{d}/config.yaml is not a final run (no `final` block): use src.final runs only")
        splits.check_clip(mcfg["data"])
        if mcfg["data"].get("normalize", False):
            own = envs.resolve_normalizer_path(mcfg["data"]["normalizer_path"]).resolve()
            if own != (d / "normalizer.json").resolve():
                raise ValueError(f"{d}/config.yaml: data.normalizer_path {own} is not this run's normalizer.json")
    cfg = common_val_config(dirs)
    agent = ENSEMBLE_CLASSES[mode].from_paths([d / "model_final.pt" for d in dirs], device=device)
    return agent, cfg


# --- CLI ------------------------------------------------------------------------------------

def _seed_command(args, seed: int) -> list[str]:
    cmd = [sys.executable, "-m", "src.final", "--config", str(resolve_repo_path(args.config)),
           "--seeds", str(seed), "--out", str(resolve_repo_path(args.out)), "--workers", "1"]
    if args.total_steps is not None:
        cmd += ["--total-steps", str(args.total_steps)]
    if args.overwrite:
        cmd.append("--overwrite")
    if args.quiet:
        cmd.append("--quiet")
    if args.allow_dirty:
        cmd.append("--allow-dirty")
    return cmd


def _run_subprocess(cmd: list[str]) -> int:
    return subprocess.run(cmd, cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "1"}).returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="configs/<name>.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", help="seeds to train (default: the config's seeds)")
    parser.add_argument("--out", default=DEFAULT_OUT, help=f"root of the final run dirs (default: {DEFAULT_OUT})")
    parser.add_argument("--total-steps", type=int, help="override train.total_steps")
    parser.add_argument("--overwrite", action="store_true", help="retrain completed seeds")
    parser.add_argument("--workers", type=int, default=1, help="parallel subprocesses (one per seed)")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="train even if the git tree is dirty outside runs/ and eval/ (tests / dev only: "
                             "src.run_eval refuses members trained from a dirty tree)")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(resolve_repo_path(args.config).read_text())
    out = resolve_repo_path(args.out)
    splits.check_clip(cfg["data"])  # invalid data.clip -> ValueError before any data is loaded
    if args.total_steps is not None:
        if args.total_steps <= 0:
            parser.error("--total-steps must be > 0")
        cfg["train"] = {**cfg.get("train", {}), "total_steps": int(args.total_steps)}
    seeds = [int(s) for s in (args.seeds if args.seeds is not None else cfg.get("seeds", []))]
    if not seeds:
        parser.error("no seeds (pass --seeds or set seeds: in the config)")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    commit, dirty = tree_state()
    if dirty is not False and not args.allow_dirty:
        print(f"refusing: the git working tree is {'dirty' if dirty else 'unknown (git unavailable)'} outside "
              f"runs/ and eval/; commit first so summary.json's commit is the code that trains "
              f"(or pass --allow-dirty for tests / dev runs).", file=sys.stderr, flush=True)
        return 4

    todo, failed = [], []
    for s in seeds:
        status = train.existing_status(seed_dir(out, cfg["name"], s))
        if status in train.COMPLETED and not args.overwrite:
            print(f"skip {cfg['name']} seed {s}: already completed (status {status!r})", flush=True)
        else:
            todo.append(s)

    if args.workers > 1 and len(todo) > 1:
        # build the train frame once here so every worker reads the same, already cached raw data
        warm = final_train_frame(resolve_final_config(cfg, todo[0], seed_dir(out, cfg["name"], todo[0])))
        if not args.quiet:
            print(f"train frame ready: {warm.index.min()} .. {warm.index.max()} ({len(warm)} candles); "
                  f"launching {len(todo)} seeds on {args.workers} workers", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            codes = dict(zip(todo, pool.map(_run_subprocess, [_seed_command(args, s) for s in todo])))
        failed = [s for s, rc in codes.items() if rc != 0]
    else:
        for s in todo:
            try:
                summary = run_final_seed(cfg, s, out=out, overwrite=args.overwrite, verbose=not args.quiet,
                                         allow_dirty=args.allow_dirty)
                if summary["status"] != "ok":
                    failed.append(s)
            except Exception as exc:  # noqa: BLE001  (summary.json already records it; go on with the others)
                print(f"error: {cfg['name']} seed {s}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                failed.append(s)

    check_shared_normalizer(out / cfg["name"], seeds)  # once, after every seed (incl. workers) finished
    if failed:
        print(f"error: seeds not ok: {failed}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
