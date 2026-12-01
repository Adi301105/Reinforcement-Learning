"""TradingEnv construction -- FALLBACK STUB (issue #1, Setup).

Keeps the contract signatures so training can start before Ryan's pipeline is
ready. It will be REPLACED by Ryan's implementation (issue #2) without changing
the signatures. Only the environment's default reward ("log_return") is offered.
"""

from __future__ import annotations

import gym_trading_env  # noqa: F401  (registers "TradingEnv")
import gymnasium as gym
import pandas as pd
from gym_trading_env.environments import basic_reward_function

from src.splits import get_splits

# "log_return" = the environment's own default: log(pv_t / pv_{t-1}).
REWARDS = {"log_return": basic_reward_function}

SPLITS = ("train", "val", "eval")


def prepare_env_data(frame):
    """Verbatim from the notebook."""
    # TradingEnv stores history dates without timezone information.
    # Keep UTC clock times while matching that format for save_for_render().
    frame = frame.copy()
    frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
    if "date_close" in frame.columns:
        frame["date_close"] = pd.to_datetime(frame["date_close"], utc=True).dt.tz_localize(None)
    return frame


def make_env(cfg, split: str) -> gym.Env:
    """TradingEnv over one split; every env setting comes from cfg["env"]."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    env_cfg = cfg["env"]
    if env_cfg["reward"] not in REWARDS:
        raise ValueError(f"unknown reward {env_cfg['reward']!r}, expected one of {list(REWARDS)}")
    df = get_splits(cfg, include_eval=(split == "eval"))[split]
    max_duration = env_cfg.get("max_episode_duration", "max")
    return gym.make(
        "TradingEnv",
        name="BTCUSD",
        df=prepare_env_data(df),
        positions=list(env_cfg["positions"]),
        trading_fees=float(env_cfg["trading_fees"]),
        borrow_interest_rate=float(env_cfg["borrow_interest_rate"]),
        reward_function=REWARDS[env_cfg["reward"]],
        windows=env_cfg.get("windows"),
        max_episode_duration=max_duration if max_duration in (None, "max") else int(max_duration),
        verbose=0,
    )
