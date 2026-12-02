"""compute_metrics on hand-built histories (src/metrics.py fallback stub, issue #1)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.metrics import METRIC_KEYS, compute_metrics


def history(pv, positions, close=None):
    """Minimal env history: row 0 = reset state, row t = after the t-th action."""
    n = len(pv)
    close = np.linspace(100.0, 110.0, n) if close is None else close
    return pd.DataFrame({"portfolio_valuation": np.asarray(pv, float), "data_close": np.asarray(close, float),
                         "position": np.asarray(positions, float)})


def test_returns_unchanged_and_keys():
    m = compute_metrics(history([1000, 1100, 990, 1200], [0, 1, 1, 0.5], close=[100, 90, 95, 120]))
    assert set(m) == set(METRIC_KEYS)
    assert m["portfolio_return"] == pytest.approx(0.2)
    assert m["market_return"] == pytest.approx(0.2)
    assert m["excess_return"] == pytest.approx(0.0)


def test_sharpe_hourly_log_returns_annualised():
    pv = [100.0, 101.0, 100.5, 102.0, 101.0, 103.0]
    r = np.diff(np.log(pv))
    m = compute_metrics(history(pv, [1] * 6))
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(8760), rel=1e-12)
    assert m["sharpe"] > 0


@pytest.mark.parametrize("pv", [[100.0] * 5, [100.0, 100.0], [100.0]])
def test_sharpe_zero_without_variation(pv):
    assert compute_metrics(history(pv, [0] * len(pv)))["sharpe"] == 0.0


def test_max_drawdown_peak_to_trough():
    # peak 120 -> trough 90 = 25 %; the later 130 -> 110 drop is only 15.4 %
    m = compute_metrics(history([100, 120, 100, 90, 130, 110], [1] * 6))
    assert m["max_drawdown"] == pytest.approx(0.25)
    assert compute_metrics(history([100, 101, 102], [1] * 3))["max_drawdown"] == 0.0
    assert compute_metrics(history([100, 80], [1, 1]))["max_drawdown"] == pytest.approx(0.2)


def test_trades_time_in_market_and_action_dist():
    #           reset  1   2    3    4  5   6  7   8
    positions = [0,    0,  1,   1, 0.5, 0, -1, 2,  2]
    m = compute_metrics(history(np.full(9, 100.0), positions))
    assert m["n_trades"] == 5  # 0->1, 1->0.5, 0.5->0, 0->-1, -1->2
    assert m["time_in_market"] == pytest.approx(6 / 8)  # rows 1..8, position != 0
    assert m["action_dist"] == pytest.approx({"0": 2 / 8, "1": 2 / 8, "0.5": 1 / 8, "-1": 1 / 8, "2": 2 / 8})
    assert sum(m["action_dist"].values()) == pytest.approx(1.0)
    assert isinstance(m["n_trades"], int)


def test_first_action_counts_as_trade_from_initial_position():
    m = compute_metrics(history([100, 100, 100], [1, 0, 0]))  # e.g. random initial position 1
    assert m["n_trades"] == 1
    assert m["time_in_market"] == 0.0
    assert m["action_dist"] == {"0": 1.0}


def test_reset_only_history():
    m = compute_metrics(history([100.0], [0]))
    assert m["n_trades"] == 0 and m["time_in_market"] == 0.0 and m["action_dist"] == {}
    assert m["max_drawdown"] == 0.0 and m["portfolio_return"] == 0.0
