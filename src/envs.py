"""TradingEnv construction and the reward functions (contract: issue #2).

`make_env(cfg, split)` builds a gym_trading_env TradingEnv over one split of `get_splits`
(eval: normalised with the training run's saved normalizer.json). With the default config it
reproduces the notebook's environment: same observation columns, same reward.

`REWARDS` maps `cfg["env"]["reward"]` to a function of the env's `History` only. Each
function is called by TradingEnv.step right after `history.add`, so row -1 is the state after
this step (the position chosen by this step's action, the new close and portfolio value) and
row -2 the state before it. Rewards are only called while the portfolio value is > 0.
"""

from __future__ import annotations

import weakref
from pathlib import Path

import gym_trading_env  # noqa: F401  (registers "TradingEnv")
import gymnasium as gym
import numpy as np
import pandas as pd
from gym_trading_env.environments import basic_reward_function

from src.splits import check_clip, feature_names, get_splits, load_norm_stats

# Constants of the alternative rewards. Not config keys on purpose: a config key would be a
# contract change. Changing a value is a new reward (a new REWARDS entry), never an edit.
TRADE_PENALTY = 5e-4  # per position change: ~5x the 0.01 % fee, ~0.1x the hourly return std
DRAWDOWN_PENALTY = 1.0  # weight on each increase of the drawdown (a fraction of the peak)


def _log_return(history) -> float:
    """log(pv_t / pv_{t-1}), the same value as basic_reward_function."""
    return float(np.log(history["portfolio_valuation", -1] / history["portfolio_valuation", -2]))


def excess_log_return(history) -> float:
    """log(pv_t / pv_{t-1}) - log(close_t / close_{t-1}): the log return relative to holding the asset.

    Targets W2 (short bias learned from the falling train market): with the plain log return the
    agent is paid for following the train-period drift; here holding position 1 earns 0, so only
    timing relative to the market is rewarded. Fees and borrow interest still count (always long
    with no trade earns exactly 0 up to rounding; the step that trades into it earns log(1 - fee)).
    No constant.
    """
    market = np.log(history["data_close", -1] / history["data_close", -2])
    return _log_return(history) - float(market)


def log_return_trade_penalty(history) -> float:
    """log(pv_t / pv_{t-1}) - TRADE_PENALTY * [position_t != position_{t-1}].

    Targets W3 (overtrading): with the plain log return a switch costs only the 0.01 % fee.
    position_t is history row -1's "position" (the position this step's action moved to) and
    position_{t-1} row -2's (the previous one, or the initial position at the first step), so the
    penalty is applied exactly once per position change, at the step that makes it.
    Constant: TRADE_PENALTY.
    """
    changed = history["position", -1] != history["position", -2]
    return _log_return(history) - TRADE_PENALTY * float(changed)


# history -> (n, peak of portfolio_valuation over rows 0..n-1). Only a cache: the reward's value
# depends on the history's contents alone. TradingEnv.reset creates a new History, so entries never
# carry over between episodes, and they disappear with their History (weak keys).
_PEAKS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _peak_before_last(history) -> float:
    """max(portfolio_valuation[0 .. len-2]), extended incrementally over the rows added since the last call."""
    n = len(history) - 1
    pv = history["portfolio_valuation"]
    cached = _PEAKS.get(history)
    if cached is not None and cached[0] <= n:
        size, peak = cached
        for value in pv[size:n]:
            peak = max(peak, value)
    else:  # first call on this History (or an unexpected shorter one): full scan
        peak = max(pv[:n])
    _PEAKS[history] = (n, peak)
    return peak


def _drawdown_increase(pv_prev, pv_t, peak_prev) -> float:
    peak = max(peak_prev, pv_t)
    return max(0.0, (1.0 - pv_t / peak) - (1.0 - pv_prev / peak_prev))


def log_return_drawdown_penalty(history) -> float:
    """log(pv_t / pv_{t-1}) - DRAWDOWN_PENALTY * max(0, dd_t - dd_{t-1}), dd = 1 - pv / running peak of pv.

    A risk-adjusted variant of the default reward, offered as an option: no weakness in
    results/hypotheses.md motivates it yet, so it needs its own hypothesis before it is run.
    Only increases of the drawdown are penalised, so recovering is not rewarded twice. The
    running peak is over the episode's portfolio_valuation column, rows 0..t (row 0 = the
    initial value). It is cached per History and extended over new rows only, so a step costs
    O(1) amortised instead of O(t); the value equals the full recomputation
    (_log_return_drawdown_penalty_reference, checked in tests). Constant: DRAWDOWN_PENALTY.
    """
    pv_t, pv_prev = history["portfolio_valuation", -1], history["portfolio_valuation", -2]
    dd_increase = _drawdown_increase(pv_prev, pv_t, _peak_before_last(history))
    return _log_return(history) - DRAWDOWN_PENALTY * float(dd_increase)


def _log_return_drawdown_penalty_reference(history) -> float:
    """Same reward, recomputing the peak over the whole history (O(t)); the reference for tests."""
    pv = history["portfolio_valuation"]
    dd_increase = _drawdown_increase(pv[-2], pv[-1], max(pv[:-1]))
    return _log_return(history) - DRAWDOWN_PENALTY * float(dd_increase)


# "log_return" = the environment's own default (the same function object): log(pv_t / pv_{t-1}).
REWARDS = {
    "log_return": basic_reward_function,
    "excess_log_return": excess_log_return,
    "log_return_trade_penalty": log_return_trade_penalty,
    "log_return_drawdown_penalty": log_return_drawdown_penalty,
}

SPLITS = ("train", "val", "eval")
REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_normalizer_path(path) -> Path:
    """A relative normalizer_path is relative to the repo root (as train.py writes it for run
    directories inside the repo), not to the current working directory; absolute paths are kept."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def prepare_env_data(frame):
    """Verbatim from the notebook."""
    # TradingEnv stores history dates without timezone information.
    # Keep UTC clock times while matching that format for save_for_render().
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


def _eval_frame(cfg) -> pd.DataFrame:
    """Eval split; if normalize, z-scored with the train-fitted stats from cfg["data"]["normalizer_path"].

    The stats come from the saved normalizer.json of the training run, never from
    stats recomputed in this process (df.attrs). A relative normalizer_path is resolved
    against the repo root, not the CWD.
    If cfg["data"]["clip"] is set, the z-scored features are then clipped to [-clip, clip], as
    get_splits does for train/val (the clip comes from cfg; normalizer.json holds only mean/std).
    Invalid clip -> ValueError before any data is loaded.
    """
    data_cfg = cfg["data"]
    clip = check_clip(data_cfg)
    if not data_cfg.get("normalize", False):
        return get_splits(cfg, include_eval=True)["eval"]
    path = data_cfg.get("normalizer_path")
    if not path:
        raise ValueError("cfg.data.normalize is true but cfg.data.normalizer_path is missing: the eval env "
                         "must be normalised with the train-fitted normalizer.json of the training run")
    names = feature_names(cfg)
    path = resolve_normalizer_path(path)
    stats = load_norm_stats(path)
    for key in ("mean", "std"):
        if set(stats[key]) != set(names):
            raise ValueError(f"{path}: {key} features {sorted(stats[key])} do not match "
                             f"feature_names(cfg) {sorted(names)}")
    raw_data = {k: v for k, v in data_cfg.items() if k != "clip"}  # clip needs normalize; applied below
    raw_cfg = {**cfg, "data": {**raw_data, "normalize": False}}
    df = get_splits(raw_cfg, include_eval=True)["eval"]
    mean, std = pd.Series(stats["mean"])[names], pd.Series(stats["std"])[names]
    df[names] = (df[names] - mean) / std
    if clip is not None:
        df[names] = df[names].clip(-clip, clip)
    df.attrs["norm_stats"] = stats
    return df


def make_env(cfg, split: str) -> gym.Env:
    """TradingEnv over one split; every env setting comes from cfg["env"].

    Initial position: train = 'random' (library default, drawn from the global np.random);
    val = flat (position value 0, so validation runs are comparable); eval = library
    default, as in the notebook. initial_position is a position VALUE, not an index.
    max_episode_duration from cfg applies to train only; val and eval always use "max".
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    env_cfg = cfg["env"]
    if env_cfg["reward"] not in REWARDS:
        raise ValueError(f"unknown reward {env_cfg['reward']!r}, expected one of {list(REWARDS)}")
    positions = list(env_cfg["positions"])
    extra = {}
    if split == "val":
        if 0 not in positions:
            raise ValueError(f"val env starts flat, so 0 must be in cfg.env.positions, got {positions}")
        extra["initial_position"] = 0
    df = _eval_frame(cfg) if split == "eval" else get_splits(cfg)[split]
    # val/eval always run full, deterministic episodes; only train uses the cfg value
    max_duration = env_cfg.get("max_episode_duration", "max") if split == "train" else "max"
    return gym.make(
        "TradingEnv",
        name="BTCUSD",
        df=prepare_env_data(df),
        positions=positions,
        trading_fees=float(env_cfg["trading_fees"]),
        borrow_interest_rate=float(env_cfg["borrow_interest_rate"]),
        reward_function=REWARDS[env_cfg["reward"]],
        windows=env_cfg.get("windows"),
        max_episode_duration=max_duration if max_duration in (None, "max") else int(max_duration),
        verbose=0,
        **extra,
    )
