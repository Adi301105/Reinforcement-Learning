"""Contract points 11-13 (issue #2) on a real env episode: gaps not covered by tests/test_metrics.py.

Offline: synthetic OHLCV from tests/test_envs.py (the `raw` fixture).
"""

import numpy as np
import pytest

from src import envs
from src.metrics import METRIC_KEYS, compute_metrics, position_key, run_episode
from tests.test_envs import POSITIONS, SCRIPT, cfg_for, raw  # noqa: F401  (raw is a fixture)


class Scripted:
    def __init__(self, actions):
        self.actions, self.t, self.seen = list(actions), 0, []

    def choose_action_eval(self, state):
        self.seen.append(state)
        action = self.actions[self.t % len(self.actions)]
        self.t += 1
        return action


def test_run_episode_row0_is_reset_state_and_writes_nothing(raw, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = cfg_for()
    env = envs.make_env(cfg, "val")
    agent = Scripted(SCRIPT)
    hist = run_episode(agent, env, seed=0)
    n_steps = len(envs.get_splits(cfg)["val"]) - 1
    assert agent.t == n_steps and len(hist) == n_steps + 1  # row 0 + one row per action
    assert hist["position"].iloc[0] == 0  # val reset state: flat
    assert hist["portfolio_valuation"].iloc[0] == 1000  # library default initial value, before any action
    expected = [POSITIONS[SCRIPT[t % len(SCRIPT)]] for t in range(n_steps)]
    assert hist["position"].iloc[1:].tolist() == expected
    assert list(tmp_path.iterdir()) == []


def test_returns_match_env_get_metrics_on_real_episode(raw):
    cfg = cfg_for()
    env = envs.make_env(cfg, "val")
    m = compute_metrics(run_episode(Scripted(SCRIPT), env, seed=0))
    assert tuple(m) == METRIC_KEYS
    got = env.unwrapped.get_metrics()
    assert float(got["Portfolio Return"].strip("%")) == pytest.approx(100 * m["portfolio_return"], abs=0.005)
    assert float(got["Market Return"].strip("%")) == pytest.approx(100 * m["market_return"], abs=0.005)
    assert m["excess_return"] == m["portfolio_return"] - m["market_return"]
    assert m["portfolio_return"] != 0  # the episode actually traded


def test_metrics_on_real_episode_match_hand_computation(raw):
    cfg = cfg_for()
    hist = run_episode(Scripted(SCRIPT), envs.make_env(cfg, "val"), seed=0)
    m = compute_metrics(hist)
    pv = hist["portfolio_valuation"].to_numpy(float)
    r = np.log(pv[1:] / pv[:-1])
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(8760), rel=1e-12)
    dd = max(1 - pv[i] / pv[: i + 1].max() for i in range(len(pv)))
    assert m["max_drawdown"] == pytest.approx(dd, rel=1e-12) and m["max_drawdown"] > 0
    pos = hist["position"].tolist()
    assert m["n_trades"] == sum(a != b for a, b in zip(pos[:-1], pos[1:]))
    assert m["time_in_market"] == pytest.approx(np.mean(np.array(pos[1:]) != 0))
    assert set(m["action_dist"]) <= {position_key(p) for p in POSITIONS}
    for p in POSITIONS:
        share = pos[1:].count(p) / (len(pos) - 1)
        assert m["action_dist"].get(position_key(p), 0.0) == pytest.approx(share)
