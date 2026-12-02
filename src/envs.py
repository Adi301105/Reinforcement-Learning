"""TradingEnv construction -- FALLBACK STUB (issue #1, Setup).

Keeps the contract signatures so training can start before Ryan's pipeline is
ready. It will be REPLACED by Ryan's implementation (issue #2) without changing
the signatures. Only the environment's default reward ("log_return") is offered.
"""

from __future__ import annotations

from pathlib import Path

import gym_trading_env  # noqa: F401  (registers "TradingEnv")
import gymnasium as gym
import pandas as pd
from gym_trading_env.environments import basic_reward_function

from src.splits import feature_names, get_splits, load_norm_stats

# "log_return" = the environment's own default: log(pv_t / pv_{t-1}).
REWARDS = {"log_return": basic_reward_function}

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
    """
    data_cfg = cfg["data"]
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
    raw_cfg = {**cfg, "data": {**data_cfg, "normalize": False}}
    df = get_splits(raw_cfg, include_eval=True)["eval"]
    mean, std = pd.Series(stats["mean"])[names], pd.Series(stats["std"])[names]
    df[names] = (df[names] - mean) / std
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
