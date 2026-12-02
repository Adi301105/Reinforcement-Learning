"""Tests for the experiment configs in configs/*.yaml (issue #1, Experiments).

- every child of dqn_dueling changes exactly ONE leaf key (besides name / parent / change / group);
  the one documented exception is dqn_dueling_train2y_wf (one conceptual change, "2-year history
  with steps scaled to the same passes over the data"), which adds data.train_years: 2 and sets
  train.total_steps: 600000 (MULTI_LEAF_EXCEPTIONS);
- every child of dqn_dueling_gamma0999 (W8: env.windows 24 / 72; W9: hidden, weight_decay, dropout,
  total_steps) changes exactly ONE leaf too; a W9 child may ADD agent.dropout / agent.weight_decay,
  keys the parent leaves at their default 0 (OPTIONAL_DEFAULT_LEAVES);
- parents exist, names are unique and match the file names, no config reaches the eval period;
- every config is accepted by DQNConfig.from_cfg and its env settings by make_env + train_dqn
  (offline: splits._load_raw is monkeypatched with synthetic hourly OHLCV covering every config's
  train / val range; a few hundred training steps per config).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import splits
from src.agents.dqn import DQNAgent, DQNConfig, obs_dim_of, train_dqn
from src.envs import make_env
from src.splits import EVAL_START
from src.train import check_no_eval_data
from src.utils import set_seed
from tests.test_stubs import FakeLoader

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATHS = sorted((ROOT / "configs").glob("*.yaml"))
CONFIGS = {p.stem: yaml.safe_load(p.read_text()) for p in CONFIG_PATHS}
IDENTITY_KEYS = {"name", "parent", "change", "group"}
GROUPS = {"baseline", "algo", "hparam", "arch", "features", "reward", "training"}
DUELING_CHILDREN = sorted(n for n, c in CONFIGS.items() if c.get("parent") == "dqn_dueling")
GAMMA0999_CHILDREN = sorted(n for n, c in CONFIGS.items() if c.get("parent") == "dqn_dueling_gamma0999")
# children that make one CONCEPTUAL change spread over several leaves: {name: {leaf: value}}
MULTI_LEAF_EXCEPTIONS = {
    "dqn_dueling_train2y_wf": {("data", "train_years"): 2, ("train", "total_steps"): 600000},
}


# leaves a child may add because the parent leaves them at their DQNConfig default
OPTIONAL_DEFAULT_LEAVES = {("agent", "dropout"): 0.0, ("agent", "weight_decay"): 0.0}


def leaves(d, prefix=()):
    """{("data", "train_start"): value, ...}; lists are leaves."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(leaves(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def test_expected_dueling_children_exist():
    expected = {
        "dqn_dueling_train2y": (("data", "train_start"), "2024-08-17", "training"),
        "dqn_dueling_train4y": (("data", "train_start"), "2022-08-17", "training"),
        "dqn_dueling_ep168": (("env", "max_episode_duration"), 168, "training"),
        "dqn_dueling_ep720": (("env", "max_episode_duration"), 720, "training"),
        "dqn_dueling_steps100k": (("train", "total_steps"), 100000, "training"),
        "dqn_dueling_pos01": (("env", "positions"), [0, 1], "training"),
        "dqn_dueling_posm101": (("env", "positions"), [-1, 0, 1], "training"),
        "dqn_dueling_gamma090": (("agent", "gamma"), 0.9, "hparam"),
        "dqn_dueling_gamma095": (("agent", "gamma"), 0.95, "hparam"),
        "dqn_dueling_gamma0999": (("agent", "gamma"), 0.999, "hparam"),
        "dqn_dueling_lr3e-5": (("agent", "lr"), 3.0e-5, "hparam"),
        "dqn_dueling_lr3e-4": (("agent", "lr"), 3.0e-4, "hparam"),
        "dqn_dueling_lr1e-3": (("agent", "lr"), 1.0e-3, "hparam"),
        "dqn_dueling_selsharpe": (("train", "select_metric"), "sharpe", "training"),
    }
    assert set(expected) <= set(DUELING_CHILDREN)
    for name, (key, value, group) in expected.items():
        cfg = leaves(CONFIGS[name])
        got = cfg[key]
        assert (str(got) if key[1] == "train_start" else got) == value, name
        assert type(got) is type(value) or key[1] == "train_start", (name, type(got))
        assert CONFIGS[name]["group"] == group


@pytest.mark.parametrize("name", DUELING_CHILDREN)
def test_dueling_child_changes_exactly_one_leaf(name):
    parent, child = leaves(CONFIGS["dqn_dueling"]), leaves(CONFIGS[name])
    allowed = MULTI_LEAF_EXCEPTIONS.get(name, {})
    added = set(child) - set(parent)
    assert added <= set(allowed) and not set(parent) - set(child), \
        f"{name}: different keys {set(parent) ^ set(child)}"
    diff = {k for k in child if k in added or parent[k] != child[k]}
    identity = {k for k in diff if k[0] in IDENTITY_KEYS}
    assert identity <= {(k,) for k in IDENTITY_KEYS}
    other = diff - identity
    if allowed:
        assert other == set(allowed) and all(child[k] == v and type(child[k]) is type(v) for k, v in allowed.items()), \
            f"{name} changes {sorted(other)}, the documented exception allows exactly {allowed}"
    else:
        assert len(other) == 1, f"{name} changes {sorted(other)} vs dqn_dueling (must be exactly one)"
    assert child[("seeds",)] == [0, 1, 2, 3, 4]
    assert isinstance(CONFIGS[name]["change"], str) and CONFIGS[name]["change"]


def test_expected_gamma0999_children_exist():
    expected = {"dqn_dueling_gamma0999_win24": 24, "dqn_dueling_gamma0999_win72": 72}
    assert set(expected) <= set(GAMMA0999_CHILDREN)
    for name, windows in expected.items():
        cfg = CONFIGS[name]
        assert cfg["env"]["windows"] == windows and type(cfg["env"]["windows"]) is int
        assert cfg["group"] == "arch" and cfg["change"] == f"observation window {windows} h"


def test_expected_w9_children_exist():
    expected = {
        "dqn_dueling_gamma0999_hid32x32": (("agent", "hidden"), [32, 32], "arch"),
        "dqn_dueling_gamma0999_hid64": (("agent", "hidden"), [64], "arch"),
        "dqn_dueling_gamma0999_wd1e-4": (("agent", "weight_decay"), 1.0e-4, "hparam"),
        "dqn_dueling_gamma0999_drop02": (("agent", "dropout"), 0.2, "arch"),
        "dqn_dueling_gamma0999_steps150k": (("train", "total_steps"), 150000, "training"),
    }
    assert set(expected) <= set(GAMMA0999_CHILDREN)
    for name, (key, value, group) in expected.items():
        got = leaves(CONFIGS[name])[key]
        assert got == value and type(got) is type(value), (name, got)
        assert CONFIGS[name]["group"] == group
        c = DQNConfig.from_cfg(CONFIGS[name])
        assert (c.dropout, c.weight_decay) == ((0.2 if name.endswith("drop02") else 0.0),
                                               (1e-4 if name.endswith("wd1e-4") else 0.0))
    assert CONFIGS["dqn_dueling_gamma0999_steps150k"]["train"]["eval_every"] == 10000  # 15 evals


@pytest.mark.parametrize("name", GAMMA0999_CHILDREN)
def test_gamma0999_child_changes_exactly_one_leaf(name):
    parent, child = leaves(CONFIGS["dqn_dueling_gamma0999"]), leaves(CONFIGS[name])
    added = set(child) - set(parent)
    assert added <= set(OPTIONAL_DEFAULT_LEAVES) and not set(parent) - set(child), \
        f"{name}: different keys {set(parent) ^ set(child)}"
    parent = {**{k: OPTIONAL_DEFAULT_LEAVES[k] for k in added}, **parent}
    other = {k for k in child if parent[k] != child[k] and k[0] not in IDENTITY_KEYS}
    assert len(other) == 1, f"{name} changes {sorted(other)} vs dqn_dueling_gamma0999 (must be exactly one)"
    assert child[("seeds",)] == parent[("seeds",)] == [0, 1, 2, 3, 4]
    assert isinstance(CONFIGS[name]["change"], str) and CONFIGS[name]["change"]


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_identity_and_dates(name):
    cfg = CONFIGS[name]
    assert cfg["name"] == name, "config name must match its file name (run dirs use the name)"
    assert cfg["parent"] is None or cfg["parent"] in CONFIGS, f"{name}: parent {cfg['parent']!r} has no file"
    assert cfg["group"] in GROUPS
    assert len(cfg["seeds"]) >= 3
    data = cfg["data"]
    train_start, val_start, val_end = (pd.Timestamp(str(data[k]), tz="UTC")
                                       for k in ("train_start", "val_start", "val_end"))
    assert train_start < val_start < val_end <= EVAL_START
    assert (val_start, val_end) == (pd.Timestamp("2026-06-17", tz="UTC"), EVAL_START)
    DQNConfig.from_cfg(cfg)  # accepted


def test_config_names_unique():
    names = [c["name"] for c in CONFIGS.values()]
    assert len(names) == len(set(names))


# --- env settings accepted (offline, synthetic data) -------------------------------------------

def long_synthetic_ohlcv(seed=0):
    """Hourly OHLCV from the earliest config's warm-up to EVAL_START (exclusive): no eval data."""
    start = min(pd.Timestamp(str(c["data"]["train_start"]), tz="UTC") for c in CONFIGS.values()) - pd.Timedelta(days=8)
    idx = pd.date_range(start, EVAL_START, freq="h", inclusive="left", name="date_open")
    rng = np.random.default_rng(seed)
    n = len(idx)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    open_ = np.r_[close[0], close[:-1]]
    df = pd.DataFrame({"open": open_, "close": close, "volume": rng.uniform(10, 1000, n),
                       "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, n)),
                       "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, n))}, index=idx)
    df["date_close"] = df.index + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    return df


@pytest.fixture(scope="module")
def long_frame():
    return long_synthetic_ohlcv()


@pytest.fixture
def long_loader(monkeypatch, long_frame):
    splits._build_splits.cache_clear()
    fake = FakeLoader(long_frame)
    monkeypatch.setattr(splits, "_load_raw", fake)
    yield fake
    splits._build_splits.cache_clear()


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_config_env_and_short_training(long_loader, name):
    cfg = CONFIGS[name]
    envs = {split: make_env(cfg, split) for split in ("train", "val")}
    check_no_eval_data(envs)
    assert all(end <= EVAL_START for _, end in long_loader.calls)
    train_env = envs["train"]
    positions = cfg["env"]["positions"]
    assert train_env.action_space.n == len(positions)
    assert list(train_env.unwrapped.positions) == positions
    train_start = pd.Timestamp(str(cfg["data"]["train_start"]))
    assert train_env.unwrapped.df.index.min() == train_start

    # the real agent config (dueling, gamma, lr, ...), with a short warm-up so gradient steps happen
    small = {"batch_size": 32, "learning_starts": 50, "train_freq": 2, "target_update": 100, "eps_decay_steps": 200}
    dqn_cfg = DQNConfig.from_cfg({**cfg, "agent": {**cfg["agent"], **small}}, seed=0)
    set_seed(0)
    space = train_env.observation_space
    windows = cfg["env"].get("windows")
    assert space.shape == ((7,) if windows is None else (windows, 7))
    agent = DQNAgent(obs_dim_of(space), train_env.action_space.n, dqn_cfg, obs_shape=space.shape)
    duration = cfg["env"]["max_episode_duration"]
    steps = 400 if duration == "max" else 2 * int(duration) + 50  # at least two full episodes
    logs = train_dqn(agent, train_env, steps, seed=0, log_every=100, stop_on_nonfinite=True)
    assert logs["stopped"] is None and logs["steps_done"] == steps and agent.num_updates > 0
    if duration != "max":
        assert isinstance(duration, int)
        lengths = [e["episode_length"] for e in logs["episodes"]]
        assert len(lengths) >= 2 and all(n <= duration for n in lengths), (name, lengths)
    for split in envs.values():
        split.close()
