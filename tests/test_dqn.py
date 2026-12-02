"""Tests for src/agents/dqn.py (vanilla DQN) and utils.relax_warnings (issue #1)."""

import math
import warnings

import gymnasium as gym
import numpy as np
import pytest
import torch

from src import envs, splits
from src.agents import dqn as dqn_mod
from src.agents.dqn import (DQNAgent, DQNConfig, DuelingQNetwork, QNetwork, ReplayBuffer, double_dqn_targets,
                            dqn_targets, train_dqn)
from src.utils import set_seed
from tests.test_stubs import FakeLoader, small_cfg, synthetic_ohlcv


def make_agent(obs_dim=4, n_actions=2, seed=0, **overrides):
    set_seed(seed)
    base = {"hidden": [16, 16], "batch_size": 8, "buffer_size": 1000, "learning_starts": 10,
            "train_freq": 1, "target_update": 50, "eps_decay_steps": 100}
    base.update(overrides)
    return DQNAgent(obs_dim, n_actions, DQNConfig.from_cfg({"agent": base}, seed=seed))


@pytest.fixture
def loader(monkeypatch):
    splits._build_splits.cache_clear()
    fake = FakeLoader(synthetic_ohlcv())
    monkeypatch.setattr(splits, "_load_raw", fake)
    yield fake
    splits._build_splits.cache_clear()


# --- replay buffer / schedule ---------------------------------------------------------------

def test_replay_buffer_wraparound_and_sample_shapes():
    buf = ReplayBuffer(5, obs_dim=3, rng=np.random.default_rng(0))
    for i in range(7):
        buf.add(np.full(3, i), i, float(i), np.full(3, i + 1), i % 2 == 0)
    assert len(buf) == 5 and buf.pos == 2
    # slots 0,1 overwritten by transitions 5,6; slots 2..4 still hold 2..4
    assert buf.action.tolist() == [5, 6, 2, 3, 4]
    assert buf.obs[0].tolist() == [5, 5, 5] and buf.next_obs[1].tolist() == [7, 7, 7]
    assert buf.terminated.tolist() == [0.0, 1.0, 1.0, 0.0, 1.0]
    b = buf.sample(32)
    assert b["obs"].shape == (32, 3) and b["next_obs"].shape == (32, 3)
    assert b["action"].shape == b["reward"].shape == b["terminated"].shape == (32,)
    assert b["obs"].dtype == np.float32 and b["action"].dtype == np.int64
    assert set(b["action"].tolist()) <= {2, 3, 4, 5, 6}
    # consistency: each sampled row is one stored transition
    assert np.array_equal(b["reward"], b["action"].astype(np.float32))


def test_epsilon_schedule_endpoints():
    agent = make_agent(eps_start=1.0, eps_end=0.1, eps_decay_steps=100)
    assert agent.epsilon(0) == pytest.approx(1.0)
    assert agent.epsilon(50) == pytest.approx(0.55)
    assert agent.epsilon(100) == pytest.approx(0.1)
    assert agent.epsilon(10_000) == pytest.approx(0.1)


# --- targets / truncation -------------------------------------------------------------------

def test_targets_use_terminated_only():
    reward = torch.tensor([1.0, 1.0, 2.0])
    terminated = torch.tensor([0.0, 1.0, 0.0])
    next_q = torch.tensor([[3.0, 5.0], [7.0, 9.0], [-1.0, -2.0]])
    y = dqn_targets(reward, terminated, next_q, gamma=0.5)
    assert y.tolist() == pytest.approx([1.0 + 0.5 * 5.0, 1.0, 2.0 + 0.5 * -1.0])


class TruncEnv(gym.Env):
    """Never terminates, truncates every 5 steps; obs = step counter within the episode."""
    observation_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.array([0.0, 1.0], np.float32), {}

    def step(self, action):
        self.t += 1
        return np.array([self.t, 1.0], np.float32), 1.0, False, self.t == 5, {}


def test_truncated_transitions_bootstrap_with_true_final_obs():
    agent = make_agent(obs_dim=2, learning_starts=10_000)
    logs = train_dqn(agent, TruncEnv(), 20, seed=0, log_every=0)
    assert len(logs["episodes"]) == 4
    buf = agent.buffer
    assert buf.terminated[:20].sum() == 0  # truncation is never stored as terminal
    ends = [i for i in range(20) if buf.next_obs[i, 0] == 5]
    assert ends == [4, 9, 14, 19]  # true final next_obs stored, not the reset obs
    assert all(buf.obs[i + 1, 0] == 0 for i in ends[:-1])  # next transition starts after reset


# --- target network timing ------------------------------------------------------------------

def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_target_hard_update_every_n_env_steps():
    agent = make_agent(learning_starts=0, train_freq=1, target_update=5, batch_size=4)
    rng = np.random.default_rng(1)
    equal_after = []
    for _ in range(12):
        o, o2 = rng.normal(size=4), rng.normal(size=4)
        stats = agent.observe(o, int(rng.integers(2)), float(rng.normal()), o2, False)
        assert stats is not None  # a gradient step every env step
        equal_after.append(same_weights(agent.q, agent.q_target))
    assert [i + 1 for i, eq in enumerate(equal_after) if eq] == [5, 10]
    assert agent.num_updates == 12


def test_learning_starts_and_train_freq():
    agent = make_agent(learning_starts=6, train_freq=3)
    updated = [agent.observe(np.zeros(4), 0, 0.0, np.zeros(4), False) is not None for _ in range(12)]
    assert [i + 1 for i, u in enumerate(updated) if u] == [6, 9, 12]


# --- determinism / exploration RNG ----------------------------------------------------------

def cartpole_run(seed, steps=400):
    env = gym.make("CartPole-v1")
    agent = make_agent(seed=seed, learning_starts=100, target_update=100, eps_decay_steps=300)
    train_dqn(agent, env, steps, seed=seed, log_every=0)
    return agent


def test_same_seed_same_weights_and_actions():
    a, b = cartpole_run(3), cartpole_run(3)
    assert same_weights(a.q, b.q) and same_weights(a.q_target, b.q_target)
    assert np.array_equal(a.buffer.action, b.buffer.action)
    assert np.array_equal(a.buffer.obs, b.buffer.obs)
    c = cartpole_run(4)
    assert not np.array_equal(a.buffer.action, c.buffer.action)


def test_exploration_never_uses_action_space_sample(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("env.action_space.sample() must not be used")
    monkeypatch.setattr(gym.spaces.Discrete, "sample", boom)
    agent = cartpole_run(0, steps=200)
    assert len(set(agent.buffer.action[:200].tolist())) == 2


# --- config -----------------------------------------------------------------------------------

def test_n_step_not_implemented():
    with pytest.raises(NotImplementedError):
        DQNConfig.from_cfg({"agent": {"algo": "dqn", "double": False, "dueling": False, "n_step": 3}})


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("dueling", [False, True])
def test_flags_parsed_independently(double, dueling):
    c = DQNConfig.from_cfg({"agent": {"algo": "dqn", "double": double, "dueling": dueling, "n_step": 1}})
    assert (c.double, c.dueling) == (double, dueling)


def test_flags_must_be_bool():
    with pytest.raises(ValueError, match="true or false"):
        DQNConfig.from_cfg({"agent": {"double": "yes"}})


@pytest.mark.parametrize("bad", [
    {"train_freq": 0}, {"target_update": 0}, {"batch_size": 0}, {"buffer_size": 0}, {"eps_decay_steps": 0},
    {"lr": 0.0}, {"lr": -1e-3}, {"hidden": [64, 0]}, {"hidden": []}, {"gamma": -0.1}, {"gamma": 1.5},
    {"batch_size": 256, "buffer_size": 128},
])
def test_invalid_config_values_raise(bad):
    with pytest.raises(ValueError, match="invalid DQN config"):
        DQNConfig.from_cfg({"agent": bad})


def test_config_from_baseline_yaml_and_unknown_key():
    import yaml
    with open("configs/dqn_baseline.yaml") as f:
        cfg = yaml.safe_load(f)
    c = DQNConfig.from_cfg(cfg, seed=2)
    assert c.hidden == [128, 128] and c.lr == pytest.approx(1e-4) and c.seed == 2 and c.device == "cpu"
    with pytest.raises(ValueError, match="unknown cfg.agent keys"):
        DQNConfig.from_cfg({"agent": {"learning_rate": 1e-3}})


# --- warnings / trading env smoke -----------------------------------------------------------

def test_train_dqn_relaxes_gym_trading_env_error_filter():
    with warnings.catch_warnings():
        import gym_trading_env.environments  # noqa: F401  (sets filterwarnings("error") on first import)
        warnings.filterwarnings("error")  # re-apply in case it was imported earlier
        with pytest.raises(UserWarning):
            warnings.warn("would crash a run")

        def eval_fn(agent):
            warnings.warn("harmless warning during training")
            return {"ok": 1.0}

        agent = make_agent(obs_dim=2)
        logs = train_dqn(agent, TruncEnv(), 20, seed=0, log_every=0, eval_fn=eval_fn, eval_every=10)
        assert [e["step"] for e in logs["evals"]] == [10, 20]


def test_smoke_train_dqn_on_trading_env(loader):
    cfg = small_cfg()
    cfg["agent"] = {"algo": "dqn", "double": False, "dueling": False, "n_step": 1, "hidden": [32, 32],
                    "lr": 1e-3, "gamma": 0.99, "batch_size": 32, "learning_starts": 50, "train_freq": 2,
                    "target_update": 100, "eps_decay_steps": 200}
    cfg["train"] = {"device": "cpu"}
    env = envs.make_env(cfg, "train")
    set_seed(0)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, DQNConfig.from_cfg(cfg, seed=0))
    logs = train_dqn(agent, env, 600, seed=0, log_every=100)
    assert agent.num_updates == (600 - 50) // 2 + 1
    losses = [r["loss"] for r in logs["train"] if not math.isnan(r["loss"])]
    assert len(losses) >= 5 and all(math.isfinite(x) for x in losses)
    assert all(math.isfinite(r["q_mean"]) for r in logs["train"][1:])
    assert len(logs["episodes"]) >= 1  # the ~480-step train split ends (truncated) at least once


# --- choose_action_eval / save / load ---------------------------------------------------------

def test_choose_action_eval_is_greedy_and_uses_no_rng():
    agent = make_agent(obs_dim=7, n_actions=5)
    obs = np.random.default_rng(0).normal(size=(50, 7)).astype(np.float32)
    rng_state = agent.rng.bit_generator.state
    torch_state, np_state = torch.get_rng_state(), np.random.get_state()
    with torch.no_grad():
        expected = agent.q(torch.as_tensor(obs)).argmax(dim=1).tolist()
    got = [agent.choose_action_eval(o) for o in obs]
    assert got == expected and all(type(a) is int for a in got)
    assert agent.rng.bit_generator.state == rng_state  # no exploration draw
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.random.get_state()[1].tolist() == np_state[1].tolist()
    # raw float64 observation (as TradingEnv returns float32/float64 arrays) works too
    assert agent.choose_action_eval(obs[0].astype(np.float64)) == expected[0]


def test_save_load_roundtrip(tmp_path):
    agent = make_agent(obs_dim=7, n_actions=5, learning_starts=0, batch_size=4)
    rng = np.random.default_rng(1)
    for _ in range(30):  # move the weights away from their init
        agent.observe(rng.normal(size=7), int(rng.integers(5)), float(rng.normal()), rng.normal(size=7), False)
    path = tmp_path / "sub" / "model.pt"
    agent.save(path)
    torch_state = torch.get_rng_state()
    loaded = DQNAgent.load(path)
    assert torch.equal(torch.get_rng_state(), torch_state)  # load does not consume the global RNG
    assert loaded.cfg == agent.cfg
    assert (loaded.obs_dim, loaded.n_actions) == (7, 5)
    assert loaded.num_steps == agent.num_steps and loaded.num_updates == agent.num_updates
    assert same_weights(loaded.q, agent.q) and same_weights(loaded.q_target, agent.q)
    obs = rng.normal(size=(200, 7)).astype(np.float32)
    assert [loaded.choose_action_eval(o) for o in obs] == [agent.choose_action_eval(o) for o in obs]
    assert len(set(agent.choose_action_eval(o) for o in obs)) > 1  # non-trivial comparison


def test_load_rejects_non_dqn_checkpoint(tmp_path):
    path = tmp_path / "x.pt"
    torch.save({"format": 99}, path)
    with pytest.raises(ValueError, match="not a DQN checkpoint"):
        DQNAgent.load(path)



# --- Double DQN / Dueling head -----------------------------------------------------------------

def test_double_dqn_target_hand_computed():
    reward = torch.tensor([1.0, 0.0, 2.0])
    terminated = torch.tensor([0.0, 0.0, 1.0])
    next_q_online = torch.tensor([[1.0, 3.0], [5.0, 2.0], [0.0, 1.0]])  # argmax: 1, 0, 1
    next_q_target = torch.tensor([[10.0, 4.0], [7.0, 8.0], [9.0, 9.0]])  # argmax: 0, 1, (any)
    y = double_dqn_targets(reward, terminated, next_q_target, next_q_online, gamma=0.5)
    assert y.tolist() == pytest.approx([1.0 + 0.5 * 4.0, 0.0 + 0.5 * 7.0, 2.0])
    vanilla = dqn_targets(reward, terminated, next_q_target, gamma=0.5)
    assert vanilla.tolist() == pytest.approx([6.0, 4.0, 2.0])
    assert not torch.allclose(y[:2], vanilla[:2])


@pytest.mark.parametrize("double", [False, True])
def test_update_uses_the_configured_target(monkeypatch, double):
    calls = []

    def spy(name, fn):
        def wrapped(*args, **kwargs):
            calls.append(name)
            return fn(*args, **kwargs)
        return wrapped
    monkeypatch.setattr(dqn_mod, "dqn_targets", spy("vanilla", dqn_targets))
    monkeypatch.setattr(dqn_mod, "double_dqn_targets", spy("double", double_dqn_targets))
    agent = make_agent(learning_starts=0, batch_size=4, double=double)
    agent.observe(np.ones(4), 1, 1.0, np.ones(4), False)
    assert calls == ["double" if double else "vanilla"]


def test_dueling_forward_shape_and_identity():
    torch.manual_seed(0)
    net = DuelingQNetwork(7, 5, [32, 16])
    x = torch.randn(64, 7)
    q = net(x)
    assert q.shape == (64, 5)
    with torch.no_grad():
        z = net.trunk(x)
        v, a = net.value(z), net.advantage(z)
        q = net(x)
    assert v.shape == (64, 1) and a.shape == (64, 5)
    torch.testing.assert_close(q.mean(dim=1, keepdim=True), v)          # mean_a Q = V
    torch.testing.assert_close(q - v, a - a.mean(dim=1, keepdim=True))  # Q - V = A - mean(A)
    assert isinstance(make_agent(dueling=True).q, DuelingQNetwork)
    assert type(make_agent().q) is QNetwork


def _reference_vanilla_update(agent):
    """The vanilla DQN update exactly as written before the double/dueling flags existed."""
    b = agent.buffer.sample(agent.cfg.batch_size)
    obs, action = torch.as_tensor(b["obs"]), torch.as_tensor(b["action"])
    reward, next_obs = torch.as_tensor(b["reward"]), torch.as_tensor(b["next_obs"])
    terminated = torch.as_tensor(b["terminated"])
    q_taken = agent.q(obs).gather(1, action.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        y = reward + agent.cfg.gamma * (1.0 - terminated) * agent.q_target(next_obs).max(dim=1).values
    loss = torch.nn.functional.smooth_l1_loss(q_taken, y)
    agent.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.q.parameters(), agent.cfg.grad_clip)
    agent.optimizer.step()
    agent.num_updates += 1
    return {"loss": float(loss.item()), "q_mean": float(q_taken.detach().mean().item())}


def test_flags_off_is_bit_identical_to_reference_vanilla():
    a = cartpole_run(5, steps=500)
    set_seed(5)
    env = gym.make("CartPole-v1")
    b = make_agent(seed=5, learning_starts=100, target_update=100, eps_decay_steps=300,
                   double=False, dueling=False)
    b.update = lambda: _reference_vanilla_update(b)
    train_dqn(b, env, 500, seed=5, log_every=0)
    assert list(a.q.state_dict()) == ["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias",
                                      "net.4.weight", "net.4.bias"]  # vanilla checkpoint layout
    assert same_weights(a.q, b.q) and same_weights(a.q_target, b.q_target)
    assert np.array_equal(a.buffer.action, b.buffer.action)


@pytest.mark.parametrize("double", [False, True])
@pytest.mark.parametrize("dueling", [False, True])
def test_all_flag_combinations_train_on_cartpole(double, dueling):
    set_seed(0)
    agent = make_agent(seed=0, learning_starts=50, target_update=100, eps_decay_steps=200,
                       double=double, dueling=dueling)
    logs = train_dqn(agent, gym.make("CartPole-v1"), 400, seed=0, log_every=100)
    assert agent.num_updates == 400 - 50 + 1
    losses = [r["loss"] for r in logs["train"][1:]]
    assert losses and all(math.isfinite(x) for x in losses)
    assert all(math.isfinite(r["q_mean"]) for r in logs["train"][1:])


def test_save_load_dueling_double_roundtrip(tmp_path):
    agent = make_agent(obs_dim=7, n_actions=5, learning_starts=0, batch_size=4, double=True, dueling=True)
    rng = np.random.default_rng(2)
    for _ in range(30):
        agent.observe(rng.normal(size=7), int(rng.integers(5)), float(rng.normal()), rng.normal(size=7), False)
    agent.save(tmp_path / "m.pt")
    loaded = DQNAgent.load(tmp_path / "m.pt")
    assert loaded.cfg == agent.cfg and loaded.cfg.double and loaded.cfg.dueling
    assert isinstance(loaded.q, DuelingQNetwork) and same_weights(loaded.q, agent.q)
    obs = rng.normal(size=(200, 7)).astype(np.float32)
    assert [loaded.choose_action_eval(o) for o in obs] == [agent.choose_action_eval(o) for o in obs]


def test_old_checkpoint_without_flags_loads_as_vanilla(tmp_path):
    agent = make_agent(obs_dim=7, n_actions=5)
    agent.save(tmp_path / "new.pt")
    ckpt = torch.load(tmp_path / "new.pt", weights_only=True)
    del ckpt["config"]["double"], ckpt["config"]["dueling"]  # format written before the flags existed
    torch.save(ckpt, tmp_path / "old.pt")
    loaded = DQNAgent.load(tmp_path / "old.pt")
    assert not loaded.cfg.double and not loaded.cfg.dueling and type(loaded.q) is QNetwork
    obs = np.random.default_rng(3).normal(size=(100, 7)).astype(np.float32)
    assert [loaded.choose_action_eval(o) for o in obs] == [agent.choose_action_eval(o) for o in obs]


def test_algo_configs_change_exactly_one_flag():
    import yaml
    load = lambda name: yaml.safe_load(open(f"configs/{name}.yaml"))  # noqa: E731
    base = load("dqn_baseline")
    for name, flag, change in [("dqn_double", "double", "Double DQN"), ("dqn_dueling", "dueling", "Dueling head")]:
        cfg = load(name)
        assert (cfg["name"], cfg["parent"], cfg["change"], cfg["group"]) == (name, "dqn_baseline", change, "algo")
        expected = {**base, "name": name, "parent": "dqn_baseline", "change": change, "group": "algo",
                    "agent": {**base["agent"], flag: True}}
        assert cfg == expected
        assert base["agent"][flag] is False
        DQNConfig.from_cfg(cfg)  # accepted


@pytest.mark.parametrize("flags, label", [({}, "Vanilla DQN"), ({"double": True}, "Double DQN"),
                                          ({"dueling": True}, "Dueling DQN"),
                                          ({"double": True, "dueling": True}, "Double Dueling DQN")])
def test_cartpole_plot_suptitle_names_the_algo(tmp_path, flags, label):
    import pandas as pd

    from src import sanity_cartpole as sc
    steps = np.arange(1000, 10_001, 1000)
    ep = pd.DataFrame({"seed": 0, "kind": "episode", "step": steps, "episode_return": steps / 50.0})
    ev = pd.DataFrame({"seed": 0, "kind": "eval", "step": steps[4::5], "eval_mean": [200.0, 500.0]})
    fig = sc.plot(pd.concat([ep, ev], ignore_index=True), tmp_path / "lc.png", [0],
                  sc.algo_label({**sc.AGENT_CFG, **flags}))
    assert fig._suptitle.get_text() == f"{label} on CartPole-v1"
    assert [ax.get_title() for ax in fig.axes][0].startswith("Training episode return")
    assert (tmp_path / "lc.png").exists()


# --- W9 regularisation: dropout / weight decay -------------------------------------------------

@pytest.mark.parametrize("bad", [{"dropout": -0.1}, {"dropout": 1.0}, {"dropout": 1.5},
                                 {"weight_decay": -1e-4}, {"weight_decay": float("inf")}])
def test_invalid_regularisation_values_raise(bad):
    with pytest.raises(ValueError, match="invalid DQN config"):
        DQNConfig.from_cfg({"agent": bad})


@pytest.mark.parametrize("bad", [{"dropout": True}, {"weight_decay": True}, {"weight_decay": False}])
def test_regularisation_bool_rejected(bad):
    with pytest.raises(ValueError, match="must be a number"):
        DQNConfig.from_cfg({"agent": bad})


def test_regularisation_parsed_as_float():
    c = DQNConfig.from_cfg({"agent": {"dropout": "0.2", "weight_decay": "1.0e-4"}})
    assert (c.dropout, c.weight_decay) == (0.2, 1e-4) and type(c.dropout) is float and type(c.weight_decay) is float
    d = DQNConfig.from_cfg({"agent": {}})
    assert (d.dropout, d.weight_decay) == (0.0, 0.0)


@pytest.mark.parametrize("dueling", [False, True])
def test_defaults_no_dropout_module_and_plain_adam(dueling):
    agent = make_agent(dueling=dueling)
    for net in (agent.q, agent.q_target):
        assert not any(isinstance(m, torch.nn.Dropout) for m in net.modules())
    assert type(agent.optimizer) is torch.optim.Adam
    assert agent.optimizer.defaults["weight_decay"] == 0
    keys = list(agent.q.state_dict())
    if dueling:
        assert keys == ["trunk.0.weight", "trunk.0.bias", "trunk.2.weight", "trunk.2.bias", "value.weight",
                        "value.bias", "advantage.weight", "advantage.bias"]
    else:
        assert keys == ["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"]


@pytest.mark.parametrize("dueling", [False, True])
def test_dropout_after_every_hidden_relu_and_adamw(dueling):
    agent = make_agent(dueling=dueling, hidden=[16, 8, 4], dropout=0.3, weight_decay=1e-4)
    seq = agent.q.trunk if dueling else agent.q.net
    mods = list(seq)
    relus = [i for i, m in enumerate(mods) if isinstance(m, torch.nn.ReLU)]
    assert len(relus) == 3
    for i in relus:
        assert isinstance(mods[i + 1], torch.nn.Dropout) and mods[i + 1].p == 0.3
    assert sum(isinstance(m, torch.nn.Dropout) for m in agent.q.modules()) == 3
    assert type(agent.optimizer) is torch.optim.AdamW
    assert agent.optimizer.defaults["weight_decay"] == 1e-4 and agent.optimizer.defaults["lr"] == agent.cfg.lr
    # weight decay alone: AdamW, no dropout; dropout alone: Adam
    assert type(make_agent(weight_decay=1e-4).optimizer) is torch.optim.AdamW
    assert type(make_agent(dropout=0.3).optimizer) is torch.optim.Adam


def _filled_dropout_agent(double=False, dueling=True, p=0.5):
    agent = make_agent(obs_dim=7, n_actions=5, learning_starts=0, batch_size=16, double=double, dueling=dueling,
                       dropout=p)
    rng = np.random.default_rng(4)
    for _ in range(40):
        agent.observe(rng.normal(size=7), int(rng.integers(5)), float(rng.normal()), rng.normal(size=7), False)
    return agent


@pytest.mark.parametrize("double", [False, True])
def test_dropout_off_in_every_action_path(double):
    agent = _filled_dropout_agent(double=double)
    assert agent.num_updates == 40
    assert not agent.q.training and not agent.q_target.training  # back to eval after update
    obs = np.random.default_rng(5).normal(size=(100, 7)).astype(np.float32)
    torch_state = torch.get_rng_state()
    q1 = np.stack([agent.q_values(o) for o in obs])
    q2 = np.stack([agent.q_values(o) for o in obs])
    assert np.array_equal(q1, q2)  # deterministic: no dropout
    with torch.no_grad():
        agent.q.eval()
        ref = agent.q(torch.as_tensor(obs)).numpy()
    np.testing.assert_allclose(q1, ref, rtol=1e-6, atol=1e-6)
    greedy = ref.argmax(axis=1).tolist()
    assert [agent.choose_action_eval(o) for o in obs] == greedy
    assert [agent.greedy_action(o) for o in obs] == greedy
    assert [agent.act(o, explore=False) for o in obs] == greedy
    assert torch.equal(torch.get_rng_state(), torch_state)  # dropout masks would draw from the torch RNG
    # the same in train mode differs (dropout really is in the network)
    agent.q.train()
    with torch.no_grad():
        assert not np.array_equal(agent.q(torch.as_tensor(obs)).numpy(), ref)
    agent.q.eval()


def test_dropout_only_in_the_loss_forward_pass(monkeypatch):
    """update(): the online forward on obs runs in train mode; Double DQN's argmax over next_obs and
    the target network run in eval mode; the online net is in eval mode afterwards."""
    agent = _filled_dropout_agent(double=True)
    modes = []
    for name in ("q", "q_target"):
        net = getattr(agent, name)
        orig = net.forward
        monkeypatch.setattr(net, "forward", lambda x, _o=orig, _n=name, _net=net: (modes.append((_n, _net.training)), _o(x))[1])
    agent.update()
    assert modes == [("q", True), ("q_target", False), ("q", False)]
    assert not agent.q.training
    modes.clear()
    agent.q_values(np.zeros(7, np.float32))
    agent.act(np.zeros(7, np.float32), explore=True)
    assert modes and all(not training for _, training in modes)


def test_dropout_mode_restored_when_forward_raises(monkeypatch):
    agent = _filled_dropout_agent()
    monkeypatch.setattr(agent.q, "forward", lambda x: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        agent.update()
    assert not agent.q.training


def test_dropout_and_weight_decay_train_on_cartpole():
    set_seed(0)
    agent = make_agent(seed=0, learning_starts=50, target_update=100, eps_decay_steps=200, dueling=True,
                       dropout=0.2, weight_decay=1e-4)
    logs = train_dqn(agent, gym.make("CartPole-v1"), 400, seed=0, log_every=100)
    assert agent.num_updates == 400 - 50 + 1
    assert all(math.isfinite(r["loss"]) and math.isfinite(r["q_mean"]) for r in logs["train"][1:])
    assert not agent.q.training and not agent.q_target.training


def test_dropout_weight_decay_save_load_roundtrip(tmp_path):
    agent = _filled_dropout_agent(p=0.25)
    agent.cfg = DQNConfig(**{**agent.cfg.__dict__, "weight_decay": 1e-4})  # recorded in the checkpoint
    agent.save(tmp_path / "m.pt")
    loaded = DQNAgent.load(tmp_path / "m.pt")
    assert loaded.cfg == agent.cfg and (loaded.cfg.dropout, loaded.cfg.weight_decay) == (0.25, 1e-4)
    assert sum(isinstance(m, torch.nn.Dropout) for m in loaded.q.modules()) == 2
    assert not loaded.q.training and not loaded.q_target.training
    assert same_weights(loaded.q, agent.q)
    obs = np.random.default_rng(6).normal(size=(100, 7)).astype(np.float32)
    assert [loaded.choose_action_eval(o) for o in obs] == [agent.choose_action_eval(o) for o in obs]
    assert np.array_equal(np.stack([loaded.q_values(o) for o in obs]), np.stack([agent.q_values(o) for o in obs]))


def test_old_checkpoint_without_regularisation_loads_with_zero(tmp_path):
    agent = make_agent(obs_dim=7, n_actions=5, dueling=True)
    agent.save(tmp_path / "new.pt")
    ckpt = torch.load(tmp_path / "new.pt", weights_only=True)
    del ckpt["config"]["dropout"], ckpt["config"]["weight_decay"]  # written before W9
    torch.save(ckpt, tmp_path / "old.pt")
    loaded = DQNAgent.load(tmp_path / "old.pt")
    assert (loaded.cfg.dropout, loaded.cfg.weight_decay) == (0.0, 0.0) and loaded.cfg == agent.cfg
    assert not any(isinstance(m, torch.nn.Dropout) for m in loaded.q.modules())
    assert not loaded.q.training
    obs = np.random.default_rng(3).normal(size=(100, 7)).astype(np.float32)
    assert [loaded.choose_action_eval(o) for o in obs] == [agent.choose_action_eval(o) for o in obs]


def test_resolved_config_omits_default_regularisation(tmp_path):
    """Default runs write config.yaml exactly as before W9 (old and new seeds of one config stay
    ensemble-compatible); set values are written and read back."""
    from src.train import resolve_config
    base = small_cfg()
    base["train"] = {"total_steps": 100, "eval_every": 50}
    r = resolve_config(base, 0, tmp_path)
    assert "dropout" not in r["agent"] and "weight_decay" not in r["agent"]
    assert DQNConfig.from_cfg(r).dropout == 0.0
    r2 = resolve_config({**base, "agent": {**base.get("agent", {}), "dropout": 0.2, "weight_decay": 1e-4}}, 0, tmp_path)
    assert (r2["agent"]["dropout"], r2["agent"]["weight_decay"]) == (0.2, 1e-4)
    assert DQNConfig.from_cfg(r2).dropout == 0.2


def test_ensemble_of_dropout_members_is_deterministic(tmp_path):
    from src.agents.ensemble import EnsembleAgent
    paths = []
    for seed in (0, 1, 2):
        agent = make_agent(obs_dim=7, n_actions=5, seed=seed, learning_starts=0, batch_size=16, dueling=True,
                           dropout=0.5)
        rng = np.random.default_rng(seed)
        for _ in range(20):
            agent.observe(rng.normal(size=7), int(rng.integers(5)), float(rng.normal()), rng.normal(size=7), False)
        agent.save(tmp_path / f"m{seed}.pt")
        paths.append(tmp_path / f"m{seed}.pt")
    obs = np.random.default_rng(7).normal(size=(50, 7)).astype(np.float32)
    for mode in ("mean_q", "vote"):
        ens = EnsembleAgent.from_paths(paths, mode=mode)
        assert [ens.choose_action_eval(o) for o in obs] == [ens.choose_action_eval(o) for o in obs]
        assert np.array_equal(np.stack([ens.q_values(o) for o in obs]), np.stack([ens.q_values(o) for o in obs]))
