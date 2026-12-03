"""Tests for the experiment configs in configs/*.yaml (issue #1, Experiments).

- every child of dqn_dueling changes exactly ONE leaf key (besides name / parent / change / group);
  the one documented exception is dqn_dueling_train2y_wf (one conceptual change, "2-year history
  with steps scaled to the same passes over the data"), which adds data.train_years: 2 and sets
  train.total_steps: 600000 (MULTI_LEAF_EXCEPTIONS);
- every child of dqn_dueling_gamma0999 (W8: env.windows 24 / 72; W9: hidden, weight_decay, dropout,
  total_steps; W10: data.clip) changes exactly ONE leaf too; a child may ADD agent.dropout /
  agent.weight_decay / data.clip, keys the parent leaves at their default 0 / None (OPTIONAL_DEFAULT_LEAVES);
- W10 (results/hypotheses.md): each of the 8 configs differs from its declared parent (not always
  dqn_dueling_gamma0999) in exactly the one intended leaf (W10_CHILDREN); data.clip (src.splits) reaches
  every wf3 fold config (src.sweep / src.folds), the resolved run config.yaml (src.train.resolve_config),
  and the train / val envs those build (incl. span_compare's val replay env): features within +-clip,
  equal to the unclipped z-scores clipped, and the observations bounded;
- W11 (results/hypotheses.md): the 3 reward configs (W11_CHILDREN) differ from dqn_dueling_gamma0999 only
  in env.reward, a key of src.envs.REWARDS, and keep it through the wf3 fold configs (src.sweep) and the
  resolved run config.yaml (src.train.resolve_config); the short training below covers each reward;
- parents exist, names are unique and match the file names, no config reaches the eval period;
- every config is accepted by DQNConfig.from_cfg and its env settings by make_env + train_dqn
  (offline: splits._load_raw is monkeypatched with synthetic hourly OHLCV covering every config's
  train / val range; a few hundred training steps per config); with data.clip the env features and the
  observations seen in training stay within +-clip.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import splits, sweep
from src.folds import load_fold_set
from src.agents.dqn import DQNAgent, DQNConfig, obs_dim_of, train_dqn
from src.envs import make_env
from src.splits import EVAL_START
from src.train import check_no_eval_data, resolve_config
from src.utils import set_seed
from tests.test_stubs import FakeLoader

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATHS = sorted((ROOT / "configs").glob("*.yaml"))
CONFIGS = {p.stem: yaml.safe_load(p.read_text()) for p in CONFIG_PATHS}
IDENTITY_KEYS = {"name", "parent", "change", "group"}
GROUPS = {"baseline", "algo", "hparam", "arch", "features", "data", "reward", "training"}
DUELING_CHILDREN = sorted(n for n, c in CONFIGS.items() if c.get("parent") == "dqn_dueling")
GAMMA0999_CHILDREN = sorted(n for n, c in CONFIGS.items() if c.get("parent") == "dqn_dueling_gamma0999")
# children that make one CONCEPTUAL change spread over several leaves: {name: {leaf: value}}
MULTI_LEAF_EXCEPTIONS = {
    "dqn_dueling_train2y_wf": {("data", "train_years"): 2, ("train", "total_steps"): 600000},
}


# leaves a child may add because the parent leaves them at their DQNConfig default
OPTIONAL_DEFAULT_LEAVES = {("agent", "dropout"): 0.0, ("agent", "weight_decay"): 0.0, ("data", "clip"): None}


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


G = "dqn_dueling_gamma0999"
# W10: {config: (declared parent, the one changed leaf, its value, group)}
W10_CHILDREN = {
    f"{G}_clip5": (G, ("data", "clip"), 5, "data"),
    f"{G}_clip5_rv": (f"{G}_clip5", ("data", "feature_set"), "returns_vol", "features"),
    f"{G}_clip5_tech": (f"{G}_clip5", ("data", "feature_set"), "technical", "features"),
    f"{G}_clip5_time": (f"{G}_clip5", ("data", "feature_set"), "time", "features"),
    f"{G}_clip5_drop02": (f"{G}_clip5", ("agent", "dropout"), 0.2, "arch"),
    f"{G}_clip5_drop02_rv": (f"{G}_clip5_drop02", ("data", "feature_set"), "returns_vol", "features"),
    f"{G}_clip5_drop02_tech": (f"{G}_clip5_drop02", ("data", "feature_set"), "technical", "features"),
    f"{G}_clip5_drop02_time": (f"{G}_clip5_drop02", ("data", "feature_set"), "time", "features"),
}


def test_w10_configs_exist():
    w10 = {n for n in CONFIGS if n.startswith(f"{G}_clip5")}
    assert w10 == set(W10_CHILDREN)


@pytest.mark.parametrize("name", sorted(W10_CHILDREN))
def test_w10_child_changes_exactly_the_intended_leaf(name):
    parent_name, key, value, group = W10_CHILDREN[name]
    cfg = CONFIGS[name]
    assert cfg["parent"] == parent_name and cfg["group"] == group
    assert isinstance(cfg["change"], str) and cfg["change"]
    parent, child = leaves(CONFIGS[parent_name]), leaves(cfg)
    added = set(child) - set(parent)
    assert added <= set(OPTIONAL_DEFAULT_LEAVES) and not set(parent) - set(child), \
        f"{name}: different keys {set(parent) ^ set(child)}"
    parent = {**{k: OPTIONAL_DEFAULT_LEAVES[k] for k in added}, **parent}
    other = {k for k in child if parent[k] != child[k] and k[0] not in IDENTITY_KEYS}
    assert other == {key}, f"{name} changes {sorted(other)} vs {parent_name} (must be exactly {key})"
    assert child[key] == value and type(child[key]) is type(value), (name, child[key])
    assert child[("seeds",)] == [0, 1, 2, 3, 4]
    # every W10 config keeps the clip and the same train / val dates as dqn_dueling_gamma0999
    assert child[("data", "clip")] == 5
    for k in ("train_start", "val_start", "val_end"):
        assert child[("data", k)] == leaves(CONFIGS[G])[("data", k)]
    assert DQNConfig.from_cfg(cfg).dropout == (0.2 if "_drop02" in name else 0.0)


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
    n_obs = len(splits.feature_names(cfg)) + 2   # + the env's 2 dynamic features
    assert space.shape == ((n_obs,) if windows is None else (windows, n_obs))
    agent = DQNAgent(obs_dim_of(space), train_env.action_space.n, dqn_cfg, obs_shape=space.shape)
    duration = cfg["env"]["max_episode_duration"]
    steps = 400 if duration == "max" else 2 * int(duration) + 50  # at least two full episodes
    logs = train_dqn(agent, train_env, steps, seed=0, log_every=100, stop_on_nonfinite=True)
    assert logs["stopped"] is None and logs["steps_done"] == steps and agent.num_updates > 0
    clip = cfg["data"].get("clip")
    if clip is not None:   # clipped observations: the env's feature columns, and what the agent is fed
        names = splits.feature_names(cfg)
        for split in envs.values():
            assert split.unwrapped.df[names].abs().to_numpy().max() <= clip
        obs, _ = train_env.reset(seed=0)
        seen = [obs]
        for a in np.random.default_rng(0).integers(0, train_env.action_space.n, 50):
            seen.append(train_env.step(int(a))[0])
        assert np.abs(np.asarray(seen)[..., :len(names)]).max() <= clip
    if duration != "max":
        assert isinstance(duration, int)
        lengths = [e["episode_length"] for e in logs["episodes"]]
        assert len(lengths) >= 2 and all(n <= duration for n in lengths), (name, lengths)
    for split in envs.values():
        split.close()


# --- W10: data.clip through the wf3 folds, the resolved run config and the train / val / replay envs ---

WF3 = load_fold_set(ROOT / "configs" / "folds" / "wf3.yaml")


@pytest.mark.parametrize("name", sorted(W10_CHILDREN))
def test_w10_clip_reaches_fold_configs_run_config_and_envs(long_loader, tmp_path, name):
    from src.span_compare import Histories

    cfg = CONFIGS[name]
    clip = cfg["data"]["clip"]
    names = splits.feature_names(cfg)
    derived = sweep.expand_fold_configs([(ROOT / "configs" / f"{name}.yaml", cfg)], WF3, out=tmp_path)
    assert len(derived) == len(WF3["folds"])
    for k, (path, fold_cfg) in enumerate(derived, start=1):
        assert fold_cfg["data"]["clip"] == clip and fold_cfg["fold"] == k
        # what src.train writes to the run's config.yaml (and eval / span_compare replays read back)
        resolved = yaml.safe_load(yaml.safe_dump(resolve_config(fold_cfg, 0, tmp_path / f"fold{k}" / "seed0")))
        assert resolved["data"]["clip"] == clip and resolved["data"]["normalize"] is True
        unclipped = {**resolved, "data": {**resolved["data"], "clip": None}}
        if k != len(derived):   # building every fold's frames is slow; the last fold covers the env path
            continue
        replay = Histories(tmp_path)._val_env(resolved).unwrapped.df   # span_compare's val replay env
        n_clipped = 0
        for split in ("train", "val"):
            got = make_env(resolved, split).unwrapped.df
            ref = make_env(unclipped, split).unwrapped.df
            n_clipped += int((ref[names].abs() > clip).to_numpy().sum())
            assert got[names].abs().to_numpy().max() <= clip
            pd.testing.assert_frame_equal(got[names], ref[names].clip(-clip, clip), check_exact=True)
            if split == "val":
                pd.testing.assert_frame_equal(replay, got, check_exact=True)
        assert n_clipped > 0, "clip 5 must bite at least once on this synthetic data (else the check is vacuous)"
        # normalizer.json (train-fitted stats) is the same with and without the clip
        assert splits.get_splits(resolved)["train"].attrs["norm_stats"] == \
            splits.get_splits(unclipped)["train"].attrs["norm_stats"]
    assert all(end <= EVAL_START for _, end in long_loader.calls)


# --- W11: the training reward (env.reward), one change each vs dqn_dueling_gamma0999 -------------------

# W11: {config: its env.reward}; parent dqn_dueling_gamma0999 (reward log_return), group reward
W11_CHILDREN = {
    f"{G}_rexcess": "excess_log_return",
    f"{G}_rtrade": "log_return_trade_penalty",
    f"{G}_rdd": "log_return_drawdown_penalty",
}


def test_w11_configs_exist():
    assert {n for n, c in CONFIGS.items() if c.get("group") == "reward"} == set(W11_CHILDREN)
    assert CONFIGS[G]["env"]["reward"] == "log_return"


@pytest.mark.parametrize("name", sorted(W11_CHILDREN))
def test_w11_child_changes_only_the_reward(name):
    from src.envs import REWARDS

    cfg = CONFIGS[name]
    assert cfg["parent"] == G and cfg["group"] == "reward"
    assert isinstance(cfg["change"], str) and cfg["change"]
    parent, child = leaves(CONFIGS[G]), leaves(cfg)
    assert set(parent) == set(child), f"{name}: different keys {set(parent) ^ set(child)}"
    other = {k for k in child if parent[k] != child[k] and k[0] not in IDENTITY_KEYS}
    assert other == {("env", "reward")}, f"{name} changes {sorted(other)} vs {G} (must be exactly env.reward)"
    assert child[("env", "reward")] == W11_CHILDREN[name] and W11_CHILDREN[name] in REWARDS
    assert child[("seeds",)] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("name", sorted(W11_CHILDREN))
def test_w11_reward_reaches_fold_configs_and_run_config(tmp_path, name):
    cfg = CONFIGS[name]
    derived = sweep.expand_fold_configs([(ROOT / "configs" / f"{name}.yaml", cfg)], WF3, out=tmp_path)
    assert len(derived) == len(WF3["folds"])
    sweep.write_fold_configs(derived)   # the config_fold.yaml files the fold jobs train from
    for k, (path, fold_cfg) in enumerate(derived, start=1):
        assert fold_cfg["env"]["reward"] == W11_CHILDREN[name] and fold_cfg["fold"] == k
        assert yaml.safe_load(Path(path).read_text())["env"]["reward"] == W11_CHILDREN[name]
        resolved = yaml.safe_load(yaml.safe_dump(resolve_config(fold_cfg, 0, tmp_path / f"fold{k}" / "seed0")))
        assert resolved["env"]["reward"] == W11_CHILDREN[name]
