"""Tests for src/envs.py: make_env (observation shape, notebook equivalence) and the REWARDS (issue #2).

Offline: `splits._load_raw` is monkeypatched with a synthetic valid hourly OHLCV frame.
The eval split is only reached through make_env(cfg, "eval"), on synthetic data.
"""

import gym_trading_env  # noqa: F401  (registers "TradingEnv")
import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from gym_trading_env.environments import basic_reward_function

from src import envs, splits
from src.features import FEATURE_SETS

SETS = sorted(FEATURE_SETS)
GRID_START = pd.Timestamp("2026-03-01", tz="UTC")
GRID_END = pd.Timestamp("2026-10-01", tz="UTC")
TRAIN_START = pd.Timestamp("2026-05-01", tz="UTC")
VAL_START = pd.Timestamp("2026-05-21", tz="UTC")
VAL_END = pd.Timestamp("2026-05-31", tz="UTC")
POSITIONS = [-1, 0, 0.5, 1, 2]
FEE = 0.01 / 100
# A scripted episode: flat, long, a repeated position, short, leverage, back to flat, long and held.
SCRIPT = [1, 1, 3, 3, 3, 0, 0, 4, 2, 2, 1, 3] + [3] * 40 + [0, 4, 0, 4, 1] * 6


def synthetic_ohlcv(seed=0):
    idx = pd.date_range(GRID_START, GRID_END, freq="h", inclusive="left", name="date_open")
    rng = np.random.default_rng(seed)
    n = len(idx)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, n))
    volume = rng.uniform(10, 1000, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    df["date_close"] = df.index + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    return df


@pytest.fixture
def raw(monkeypatch):
    splits._build_splits.cache_clear()
    frame = synthetic_ohlcv()

    def fake_load(start, end):
        return frame.loc[(frame.index >= start) & (frame.index < end)].copy()

    monkeypatch.setattr(splits, "_load_raw", fake_load)
    yield frame
    splits._build_splits.cache_clear()


def cfg_for(feature_set="default", reward="log_return", windows=None, **data_overrides):
    data = {"train_start": "2026-05-01", "val_start": "2026-05-21", "val_end": "2026-05-31",
            "feature_set": feature_set, "normalize": True}
    data.update(data_overrides)
    return {
        "data": data,
        "env": {"positions": list(POSITIONS), "trading_fees": 0.0001, "borrow_interest_rate": 0.000003,
                "reward": reward, "windows": windows, "max_episode_duration": "max"},
    }


def with_normalizer(cfg, tmp_path):
    """cfg + normalizer_path to the train-fitted stats (what train.py writes for eval)."""
    path = tmp_path / "normalizer.json"
    splits.save_norm_stats(splits.get_splits(cfg)["train"].attrs["norm_stats"], path)
    return {**cfg, "data": {**cfg["data"], "normalizer_path": str(path)}}


def run_script(env, actions, seed=0):
    """Runs the actions; returns (observations incl. reset, rewards returned by step, history)."""
    obs, _ = env.reset(seed=seed)
    observations, rewards = [obs], []
    for action in actions:
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(obs)
        rewards.append(reward)
        assert not terminated
    return np.array(observations), np.array(rewards, dtype=float), env.unwrapped.historical_info


def column(history, name):
    return np.asarray(history[name], dtype=float)


# ---------------------------------------------------------------- observation shape

@pytest.mark.parametrize("feature_set", SETS)
def test_observation_shape_every_split(raw, tmp_path, feature_set):
    cfg = cfg_for(feature_set)
    n = len(splits.feature_names(cfg)) + 2
    for split, split_cfg in (("train", cfg), ("val", cfg), ("eval", with_normalizer(cfg, tmp_path))):
        env = envs.make_env(split_cfg, split)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (n,) == env.observation_space.shape
        obs, *_ = env.step(0)
        assert obs.shape == (n,)
        assert env.unwrapped._features_columns[:n - 2] == splits.feature_names(cfg)


@pytest.mark.parametrize("feature_set", SETS)
def test_observation_shape_with_windows(raw, tmp_path, feature_set):
    k = 6
    cfg = cfg_for(feature_set, windows=k)
    n = len(splits.feature_names(cfg)) + 2
    for split, split_cfg in (("train", cfg), ("val", cfg), ("eval", with_normalizer(cfg, tmp_path))):
        env = envs.make_env(split_cfg, split)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (k, n) == env.observation_space.shape
        obs, *_ = env.step(1)
        assert obs.shape == (k, n)


# ---------------------------------------------------------------- notebook equivalence

def notebook_frame(raw):
    """The notebook's features, computed independently from the raw candles, train window only."""
    df = raw.loc[(raw.index >= TRAIN_START - pd.Timedelta(days=7)) & (raw.index < VAL_END)].copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    df = df.dropna()
    return df.loc[(df.index >= TRAIN_START) & (df.index < VAL_START)]


def test_default_config_reproduces_notebook_env(raw):
    cfg = cfg_for(normalize=False)
    ours = envs.make_env(cfg, "train")
    notebook = gym.make("TradingEnv", name="BTCUSD", df=envs.prepare_env_data(notebook_frame(raw)),
                        positions=[-1, 0, 0.5, 1, 2], trading_fees=0.01 / 100,
                        borrow_interest_rate=0.0003 / 100)
    assert ours.unwrapped._features_columns == notebook.unwrapped._features_columns
    assert ours.unwrapped.df.index.equals(notebook.unwrapped.df.index)
    actions = list(np.random.default_rng(1).integers(len(POSITIONS), size=200))
    out = {}
    for name, env in (("ours", ours), ("notebook", notebook)):
        np.random.seed(123)  # the 'random' initial position is drawn from the global np.random
        out[name] = run_script(env, actions)
    obs_a, rew_a, hist_a = out["ours"]
    obs_b, rew_b, hist_b = out["notebook"]
    assert hist_a["position", 0] == hist_b["position", 0]
    np.testing.assert_array_equal(obs_a, obs_b)
    np.testing.assert_array_equal(rew_a, rew_b)
    np.testing.assert_array_equal(column(hist_a, "portfolio_valuation"), column(hist_b, "portfolio_valuation"))
    assert np.std(rew_a) > 0


# ---------------------------------------------------------------- rewards

def test_rewards_registry():
    assert set(envs.REWARDS) == {"log_return", "excess_log_return", "log_return_trade_penalty",
                                 "log_return_drawdown_penalty"}
    assert envs.REWARDS["log_return"] is basic_reward_function


def test_log_return_is_env_builtin(raw):
    env = envs.make_env(cfg_for(), "val")
    assert env.unwrapped.reward_function is basic_reward_function
    _, rewards, history = run_script(env, SCRIPT)
    pv = column(history, "portfolio_valuation")
    np.testing.assert_allclose(rewards, np.log(pv[1:] / pv[:-1]), rtol=0, atol=1e-15)


def scripted(raw, reward):
    """val env (starts flat, position 0) driven by SCRIPT with the given reward."""
    env = envs.make_env(cfg_for(reward=reward), "val")
    _, rewards, history = run_script(env, SCRIPT)
    pv, close, position = (column(history, c) for c in ("portfolio_valuation", "data_close", "position"))
    np.testing.assert_array_equal(column(history, "reward")[1:], rewards)
    return rewards, pv, close, position, np.log(pv[1:] / pv[:-1])


def test_excess_log_return_hand_computed(raw):
    rewards, pv, close, _, log_ret = scripted(raw, "excess_log_return")
    np.testing.assert_allclose(rewards, log_ret - np.log(close[1:] / close[:-1]), rtol=0, atol=1e-15)


def test_excess_log_return_zero_when_always_long(raw):
    """From flat, the first step trades into position 1 (fee only: excess = log(1 - fee)); holding it
    afterwards (no trade, no borrow interest at position 1) earns exactly 0 up to rounding."""
    env = envs.make_env(cfg_for(reward="excess_log_return"), "val")
    _, rewards, history = run_script(env, [3] * 100)
    assert history["position", 0] == 0
    np.testing.assert_allclose(rewards[0], np.log(1 - FEE), rtol=0, atol=1e-14)
    np.testing.assert_allclose(rewards[1:], 0.0, rtol=0, atol=1e-14)


def test_trade_penalty_hand_computed(raw):
    rewards, _, _, position, log_ret = scripted(raw, "log_return_trade_penalty")
    # positions from the script alone (val starts flat), independent of the history
    held = np.array([0.0] + [POSITIONS[a] for a in SCRIPT])
    np.testing.assert_array_equal(position, held)
    changed = held[1:] != held[:-1]
    assert 0 < changed.sum() < len(SCRIPT)  # change steps and steps that keep the position
    assert not changed[1] and changed[2]    # action 1 repeated: no penalty; then a change to 1
    np.testing.assert_allclose(rewards, log_ret - envs.TRADE_PENALTY * changed, rtol=0, atol=1e-15)
    assert envs.TRADE_PENALTY == 5e-4


def test_drawdown_penalty_hand_computed(raw):
    rewards, pv, _, _, log_ret = scripted(raw, "log_return_drawdown_penalty")
    peak = np.maximum.accumulate(pv)
    dd = 1 - pv / peak
    increase = np.maximum(0.0, np.diff(dd))
    assert (increase > 0).any() and (increase == 0).any()  # the script has drawdowns and new peaks
    np.testing.assert_allclose(rewards, log_ret - envs.DRAWDOWN_PENALTY * increase, rtol=0, atol=1e-15)
    # only increases are penalised: never above the plain log return
    assert (rewards <= log_ret + 1e-15).all()
    assert envs.DRAWDOWN_PENALTY == 1.0


def test_drawdown_penalty_cache_equals_full_recomputation(raw):
    """The cached running peak gives exactly the O(t) reference at every step, over two episodes
    (reset makes a new History, so no stale peak may carry over)."""
    env = envs.make_env(cfg_for(reward="log_return_drawdown_penalty"), "train")
    rng = np.random.default_rng(1)
    for episode in range(2):
        np.random.seed(episode)
        env.reset(seed=episode)
        done, steps = False, 0
        while not done:
            _, r, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
            assert r == envs._log_return_drawdown_penalty_reference(env.unwrapped.historical_info), \
                f"episode {episode}, step {steps}"
            done, steps = terminated or truncated, steps + 1
        assert steps == len(env.unwrapped.df) - 1


def test_drawdown_penalty_cache_is_per_env(raw):
    """Two envs stepped alternately (as when train.py evaluates val mid-training) each keep their
    own running peak: every reward equals the O(t) reference on that env's own history."""
    cfg = cfg_for(reward="log_return_drawdown_penalty")
    pair = [envs.make_env(cfg, "train"), envs.make_env(cfg, "val")]
    rng = np.random.default_rng(2)
    np.random.seed(0)
    for env in pair:
        env.reset(seed=0)
    n_steps = min(len(env.unwrapped.df) for env in pair) - 1  # stay inside the shorter episode
    assert n_steps > 100
    for step in range(n_steps):
        for env in pair:
            _, r, _, _, _ = env.step(int(rng.integers(env.action_space.n)))
            assert r == envs._log_return_drawdown_penalty_reference(env.unwrapped.historical_info), step


@pytest.mark.parametrize("reward", sorted(envs.REWARDS))
def test_every_reward_full_episode_finite(raw, tmp_path, reward):
    cfg = cfg_for(reward=reward)
    for split, split_cfg in (("train", cfg), ("val", cfg), ("eval", with_normalizer(cfg, tmp_path))):
        env = envs.make_env(split_cfg, split)
        rng = np.random.default_rng(0)
        np.random.seed(0)
        env.reset(seed=0)
        rewards, done = [], False
        while not done:
            _, r, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
            rewards.append(r)
            done = terminated or truncated
        assert not terminated, f"{reward}/{split}: portfolio value reached 0"
        assert len(rewards) == len(env.unwrapped.df) - 1  # a full episode
        assert np.isfinite(rewards).all(), f"{reward}/{split}"
        assert np.std(rewards) > 0


def test_unknown_reward_raises(raw):
    with pytest.raises(ValueError, match="unknown reward"):
        envs.make_env(cfg_for(reward="sharpe"), "train")
