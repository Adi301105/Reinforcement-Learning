"""Episode rollout and metrics -- FALLBACK STUB (issue #1, Setup).

Keeps the contract signatures so training can start before Ryan's pipeline is
ready. It will be REPLACED by Ryan's implementation (issue #2) without changing
the signatures.

Conventions of compute_metrics(history) (history = run_episode's env history; row 0 is the
reset state, row t >= 1 the state after the agent's t-th action):
- portfolio_return / market_return: same formulas as env.get_metrics(), unrounded.
- excess_return = portfolio_return - market_return.
- sharpe: mean / std (sample std, ddof=1) of the hourly portfolio LOG returns
  log(pv_t / pv_{t-1}), annualised with sqrt(8760); 0.0 if there are fewer than 2 returns
  or the std is 0 (e.g. always flat). No risk-free rate.
- max_drawdown: largest peak-to-trough decline of portfolio_valuation, as a positive
  fraction (0.25 = -25 %); 0.0 if the valuation never falls below a previous peak.
- n_trades: number of steps whose position differs from the previous row's position
  (the first action is compared with the reset row's initial position).
- time_in_market: fraction of steps (rows 1..T) with position != 0.
- action_dist: {position value formatted with "{:g}" (e.g. "-1", "0", "0.5"): fraction of
  steps (rows 1..T) holding that position}; only positions that occur are listed.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

METRIC_KEYS = ("portfolio_return", "market_return", "excess_return", "sharpe",
               "max_drawdown", "n_trades", "time_in_market", "action_dist")

HOURS_PER_YEAR = 8760


def run_episode(agent, env, seed=None) -> pd.DataFrame:
    """Play one greedy episode with agent.choose_action_eval and return the env history.

    One row per step (row 0 is the reset state), columns = the History's columns.
    Writes no files.
    """
    obs, _ = env.reset(seed=seed)
    terminated = truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, _ = env.step(agent.choose_action_eval(obs))
    hist = env.unwrapped.historical_info
    return pd.DataFrame(hist.history_storage[: len(hist)], columns=hist.columns).infer_objects()


def position_key(value) -> str:
    """Key used in action_dist for a position value: -1 -> "-1", 0.5 -> "0.5", 2.0 -> "2"."""
    return f"{float(value):g}"


def compute_metrics(history: pd.DataFrame) -> dict:
    """Contract metrics from an env history (see the module docstring for the definitions)."""
    pv = history["portfolio_valuation"].to_numpy(dtype=float)
    close = history["data_close"].to_numpy(dtype=float)
    portfolio_return = float(pv[-1] / pv[0] - 1)
    market_return = float(close[-1] / close[0] - 1)

    log_ret = np.diff(np.log(pv))
    sharpe = 0.0
    if len(log_ret) >= 2:
        std = float(np.std(log_ret, ddof=1))
        if std > 0:
            sharpe = float(np.mean(log_ret) / std * math.sqrt(HOURS_PER_YEAR))

    peak = np.maximum.accumulate(pv)
    max_drawdown = float(np.max(1.0 - pv / peak))

    pos = history["position"].to_numpy(dtype=float)
    steps = pos[1:]
    n_trades = int(np.count_nonzero(pos[1:] != pos[:-1]))
    if len(steps):
        time_in_market = float(np.mean(steps != 0))
        values, counts = np.unique(steps, return_counts=True)
        action_dist = {position_key(v): float(c / len(steps)) for v, c in zip(values, counts)}
    else:
        time_in_market, action_dist = 0.0, {}

    return {
        "portfolio_return": portfolio_return,
        "market_return": market_return,
        "excess_return": portfolio_return - market_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "n_trades": n_trades,
        "time_in_market": time_in_market,
        "action_dist": action_dist,
    }
