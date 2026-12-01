"""Episode rollout and metrics -- FALLBACK STUB (issue #1, Setup).

Keeps the contract signatures so training can start before Ryan's pipeline is
ready. It will be REPLACED by Ryan's implementation (issue #2) without changing
the signatures. Only the returns are computed here; sharpe, max_drawdown,
n_trades, time_in_market and action_dist are NaN / None until Ryan fills them in.
"""

from __future__ import annotations

import pandas as pd

METRIC_KEYS = ("portfolio_return", "market_return", "excess_return", "sharpe",
               "max_drawdown", "n_trades", "time_in_market", "action_dist")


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


def compute_metrics(history: pd.DataFrame) -> dict:
    """Contract metrics from an env history.

    portfolio_return / market_return use the same formulas as env.get_metrics()
    ("Portfolio Return" / "Market Return"), unrounded (get_metrics rounds to 0.01%).
    """
    pv, close = history["portfolio_valuation"], history["data_close"]
    portfolio_return = float(pv.iloc[-1] / pv.iloc[0] - 1)
    market_return = float(close.iloc[-1] / close.iloc[0] - 1)
    return {
        "portfolio_return": portfolio_return,
        "market_return": market_return,
        "excess_return": portfolio_return - market_return,
        # TODO(Ryan, issue #2): sharpe (hourly, annualised with sqrt(8760)), max_drawdown,
        # n_trades, time_in_market, action_dist.
        "sharpe": float("nan"),
        "max_drawdown": float("nan"),
        "n_trades": float("nan"),
        "time_in_market": float("nan"),
        "action_dist": None,
    }
