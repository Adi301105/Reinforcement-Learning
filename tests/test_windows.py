"""W8: windowed observations (cfg.env.windows = N). gym-trading-env then returns (N, n_features)
observations; the agent flattens them (C order). Offline: splits._load_raw is monkeypatched with
synthetic OHLCV (tests.test_dqn.loader / tests.test_walkforward.long_loader)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src import envs, train
from src.agents.dqn import DQNAgent, DQNConfig, obs_dim_of, train_dqn
from src.agents.ensemble import EnsembleAgent
from src.metrics import compute_metrics, run_episode
from src.utils import set_seed
from tests.test_dqn import loader  # noqa: F401 (fixture)
from tests.test_stubs import small_cfg
from tests.test_walkforward import long_loader, tiny_cfg  # noqa: F401 (fixture)

WINDOWS = 4
N_FEATURES = 7  # 5 notebook features + 2 position features


def windowed_cfg(windows=WINDOWS):
    cfg = small_cfg()
    cfg["env"]["windows"] = windows
    cfg["agent"] = {"algo": "dqn", "double": False, "dueling": True, "n_step": 1, "hidden": [32, 32],
                    "lr": 1e-3, "gamma": 0.99, "batch_size": 32, "learning_starts": 50, "train_freq": 2,
                    "target_update": 100, "eps_decay_steps": 200}
    cfg["train"] = {"device": "cpu"}
    return cfg


def train_windowed(cfg, steps=400, seed=0):
    env = envs.make_env(cfg, "train")
    set_seed(seed)
    space = env.observation_space
    agent = DQNAgent(obs_dim_of(space), env.action_space.n, DQNConfig.from_cfg(cfg, seed=seed), obs_shape=space.shape)
    logs = train_dqn(agent, env, steps, seed=seed, log_every=100, stop_on_nonfinite=True)
    return agent, env, logs


def test_windowed_env_trains_and_flattens(loader):
    agent, env, logs = train_windowed(windowed_cfg())
    assert env.observation_space.shape == (WINDOWS, N_FEATURES)
    assert agent.obs_dim == WINDOWS * N_FEATURES and agent.obs_shape == (WINDOWS, N_FEATURES)
    assert logs["stopped"] is None and logs["steps_done"] == 400 and agent.num_updates > 0
    assert agent.buffer.obs.shape[1] == WINDOWS * N_FEATURES
    # the first stored transition is the flattened (C order) reset observation
    obs, _ = env.reset(seed=0)
    assert obs.shape == (WINDOWS, N_FEATURES)
    # (static feature columns only: the train env draws its initial position from the global
    # np.random, so the position columns of this second reset can differ)
    first = agent.buffer.obs[0].reshape(WINDOWS, N_FEATURES)
    np.testing.assert_array_equal(first[:, :5], obs.astype(np.float32)[:, :5])
    # the newest window row is the current candle: row t of obs t+1 == row t+1 of obs t
    nxt = agent.buffer.next_obs[0].reshape(WINDOWS, N_FEATURES)
    np.testing.assert_array_equal(nxt[:-1, :5], agent.buffer.obs[0].reshape(WINDOWS, N_FEATURES)[1:, :5])
    # greedy action on the 2-D observation == on its flattened form
    assert agent.choose_action_eval(obs) == agent.choose_action_eval(obs.reshape(-1))
    np.testing.assert_array_equal(agent.q_values(obs), agent.q_values(obs.reshape(-1)))


def test_windowed_save_load_and_ensemble(loader, tmp_path):
    cfg = windowed_cfg()
    a, _, _ = train_windowed(cfg, seed=0)
    b, _, _ = train_windowed(cfg, seed=1)
    a.save(tmp_path / "a.pt")
    b.save(tmp_path / "b.pt")
    assert torch.load(tmp_path / "a.pt", weights_only=True)["obs_shape"] == [WINDOWS, N_FEATURES]
    la = DQNAgent.load(tmp_path / "a.pt")
    assert (la.obs_dim, la.obs_shape) == (WINDOWS * N_FEATURES, (WINDOWS, N_FEATURES))
    val_env = envs.make_env(cfg, "val")
    obs = [val_env.reset(seed=0)[0]]
    for _ in range(100):
        obs.append(val_env.step(1)[0])
    assert [la.choose_action_eval(o) for o in obs] == [a.choose_action_eval(o) for o in obs]

    ens = EnsembleAgent.from_paths([tmp_path / "a.pt", tmp_path / "b.pt"], mode="vote")
    assert ens.obs_dim == WINDOWS * N_FEATURES
    for o in obs[:20]:
        q = ens.member_q_values(o)
        assert q.shape == (2, 5)
        np.testing.assert_allclose(q[0], a.q_values(o), rtol=1e-6)
    hist = run_episode(EnsembleAgent.from_paths([tmp_path / "a.pt", tmp_path / "b.pt"]), val_env)
    m = compute_metrics(hist)
    assert np.isfinite(m["portfolio_return"])


def test_old_checkpoint_without_obs_shape_loads(tmp_path):
    agent = DQNAgent(7, 5, DQNConfig(hidden=[16, 16]))
    agent.save(tmp_path / "m.pt")
    ckpt = torch.load(tmp_path / "m.pt", weights_only=True)
    del ckpt["obs_shape"]
    torch.save(ckpt, tmp_path / "old.pt")
    old = DQNAgent.load(tmp_path / "old.pt")
    assert old.obs_shape == (7,)
    states = np.random.default_rng(0).normal(size=(50, 7)).astype(np.float32)
    assert [old.choose_action_eval(s) for s in states] == [agent.choose_action_eval(s) for s in states]


def test_obs_shape_must_match_obs_dim():
    with pytest.raises(ValueError, match="obs_shape"):
        DQNAgent(10, 5, DQNConfig(hidden=[8]), obs_shape=(4, 7))


def test_train_run_with_windows(long_loader, tmp_path):
    """The full entrypoint: split-bound checks, val episodes, train_split_metrics, val length."""
    cfg = tiny_cfg("tiny_win")
    cfg["env"]["windows"] = WINDOWS
    s = train.run(cfg, 0, out=tmp_path / "runs", verbose=False)
    assert s["status"] == "ok", s["notes"]
    assert s["best_train_portfolio_return"] is not None and s["final_train_portfolio_return"] is not None
    run_dir = tmp_path / "runs" / "tiny_win" / "seed0"
    assert DQNAgent.load(run_dir / "model_final.pt").obs_shape == (WINDOWS, N_FEATURES)
    hist = pd.read_pickle(run_dir / "val_history.pkl")
    n_val = len(envs.make_env(cfg, "val").unwrapped.df)
    assert len(hist) == n_val - (WINDOWS - 1)  # the episode starts at index windows - 1
    assert json.loads((run_dir / "summary.json").read_text())["status"] == "ok"
