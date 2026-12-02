"""Tests for src/baselines.py (issue #2, point 9).

Offline: `splits._load_raw` is monkeypatched with the synthetic OHLCV of tests/test_envs.py.
Every baseline runs through the notebook's unmodified evaluate_agent (tests/notebook_eval.py).
"""

import numpy as np
import pandas as pd
import pytest

from src import envs
from src.baselines import BASELINES, AlwaysFlat, BuyAndHold, MACrossover, RandomAgent, make_baseline
from src.metrics import compute_metrics, run_episode
from tests.notebook_eval import evaluate_agent
from tests.test_envs import POSITIONS, cfg_for, raw, with_normalizer  # noqa: F401  (raw is a fixture)

NOTEBOOK_COLUMNS = ["episode", "portfolio_return", "market_return", "excess_return", "steps", "total_reward"]
FEE = 0.0001


def build(name, cfg, tmp_path):
    kw = {"random": {"seed": 0}, "ma_crossover": {}}.get(name, {})
    if name == "ma_crossover":
        cfg = with_normalizer(cfg_for("technical"), tmp_path)
    return make_baseline(name, cfg, **kw), cfg


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_each_baseline_runs_through_notebook_evaluate_agent(raw, tmp_path, name):
    agent, cfg = build(name, cfg_for(), tmp_path)
    env = envs.make_env(cfg, "val")
    csv_path = tmp_path / "evaluation_results.csv"
    df = evaluate_agent(agent, env, num_episodes=1, csv_path=csv_path)
    saved = pd.read_csv(csv_path)
    assert list(saved.columns) == NOTEBOOK_COLUMNS
    assert len(saved) == 1 and saved["steps"].iloc[0] == len(envs.get_splits(cfg)["val"]) - 1
    assert df["steps"].iloc[0] == saved["steps"].iloc[0]


def test_indices_looked_up_from_positions():
    cfg = {"env": {"positions": [0.5, 1, -1, 0]}}
    assert BuyAndHold(cfg).choose_action_eval(None) == 1
    assert AlwaysFlat(cfg).choose_action_eval(None) == 3
    with pytest.raises(ValueError, match="position 1"):
        BuyAndHold({"env": {"positions": [-1, 0]}})
    with pytest.raises(ValueError, match="position 0"):
        AlwaysFlat({"env": {"positions": [-1, 1]}})
    with pytest.raises(ValueError, match="unknown baseline"):
        make_baseline("nope", cfg)


def test_buy_and_hold_pays_one_fee_then_tracks_market(raw):
    cfg = cfg_for()
    hist = run_episode(BuyAndHold(cfg), envs.make_env(cfg, "val"))
    assert hist["position"].iloc[0] == 0  # val starts flat
    assert (hist["position"].iloc[1:] == 1).all()
    m = compute_metrics(hist)
    # one buy at row 0's close: pv_T = pv_0 * (1 - fee) * close_T / close_0, no borrow when long 1x
    assert 1 + m["portfolio_return"] == pytest.approx((1 - FEE) * (1 + m["market_return"]), rel=1e-12)
    assert m["n_trades"] == 1 and m["time_in_market"] == 1.0


def test_always_flat_never_trades_and_earns_nothing(raw):
    cfg = cfg_for()
    hist = run_episode(AlwaysFlat(cfg), envs.make_env(cfg, "val"))
    m = compute_metrics(hist)
    assert m["n_trades"] == 0 and m["time_in_market"] == 0.0
    assert m["portfolio_return"] == 0.0  # no fee, no borrow interest when flat
    assert (hist["portfolio_valuation"] == hist["portfolio_valuation"].iloc[0]).all()


def test_random_agent_reproducible_and_seed_dependent():
    cfg = cfg_for()
    a, b, c = RandomAgent(cfg, 1), RandomAgent(cfg, 1), RandomAgent(cfg, 2)
    seq = lambda agent: [agent.choose_action_eval(None) for _ in range(200)]  # noqa: E731
    sa, sb, sc = seq(a), seq(b), seq(c)
    assert sa == sb and sa != sc
    assert set(sa) == set(range(len(POSITIONS)))
    assert all(isinstance(x, int) for x in sa)
    np.random.seed(0)  # the global RNG does not affect it
    assert seq(RandomAgent(cfg, 1)) == sa


@pytest.mark.parametrize("normalize, windows", [(True, None), (False, None), (True, 3)])
def test_ma_crossover_signal_matches_raw_close_smas(raw, tmp_path, normalize, windows):
    cfg = cfg_for("technical", windows=windows, normalize=normalize)
    if normalize:
        cfg = with_normalizer(cfg, tmp_path)
    agent = MACrossover(cfg)
    env = envs.make_env(cfg, "val")
    obs, _ = env.reset()
    observations, done = [obs], False
    while not done:
        obs, _, terminated, truncated, _ = env.step(agent.choose_action_eval(obs))
        observations.append(obs)
        done = terminated or truncated
    hist = env.unwrapped.historical_info
    dates = pd.to_datetime(pd.Series(hist["date"])).dt.tz_localize("UTC")
    close = raw["close"]
    sma24, sma168 = close.rolling(24).mean(), close.rolling(168).mean()
    expected = (sma24 > sma168).loc[dates].to_numpy()
    got = np.array([agent.signal(o) for o in observations])
    assert len(got) == len(expected) and len(got) > 100
    assert (got == expected).all()
    assert 0 < expected.mean() < 1  # both branches are exercised
    positions = np.asarray(hist["position"])[1:]
    assert (positions == np.where(expected[:-1], 1, 0)).all()


def test_ma_crossover_rejects_other_sets_and_missing_normalizer(raw):
    with pytest.raises(ValueError, match="technical"):
        MACrossover(cfg_for("default"))
    with pytest.raises(ValueError, match="normalizer_path"):
        MACrossover(cfg_for("technical"))  # normalize true, no path
