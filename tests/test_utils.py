"""Tests for src/utils.py: set_seed reproducibility and get_device."""

import numpy as np
import pandas as pd
import pytest
import torch

from src import envs, splits
from src.utils import get_device, set_seed
from tests.test_stubs import FakeLoader, small_cfg, synthetic_ohlcv


@pytest.fixture
def loader(monkeypatch):
    splits._build_splits.cache_clear()
    fake = FakeLoader(synthetic_ohlcv())
    monkeypatch.setattr(splits, "_load_raw", fake)
    yield fake
    splits._build_splits.cache_clear()


def rollout(seed, n_steps=100, **env_overrides):
    cfg = small_cfg()
    cfg["env"].update(env_overrides)
    env = envs.make_env(cfg, "train")
    set_seed(seed)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(n_steps):
        env.step(int(rng.integers(env.action_space.n)))
    hist = env.unwrapped.historical_info
    return pd.DataFrame(hist.history_storage[: len(hist)], columns=hist.columns).infer_objects()


@pytest.mark.parametrize("env_overrides", [{}, {"max_episode_duration": 48}])
def test_same_seed_identical_rollouts(loader, env_overrides):
    pd.testing.assert_frame_equal(rollout(3, **env_overrides), rollout(3, **env_overrides))


def test_different_seeds_change_initial_position(loader):
    initial = {rollout(seed, n_steps=0)["position"].iloc[0] for seed in range(8)}
    assert len(initial) > 1


def test_random_episode_start_is_seeded(loader):
    starts = [rollout(seed, n_steps=0, max_episode_duration=48)["idx"].iloc[0] for seed in (0, 0, 1, 2, 3)]
    assert starts[0] == starts[1]
    assert len(set(starts)) > 1


def test_torch_reproducible():
    set_seed(7)
    a = torch.randn(5)
    set_seed(7)
    b = torch.randn(5)
    set_seed(8)
    c = torch.randn(5)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_get_device():
    assert get_device() == torch.device("cpu")
    assert get_device("cpu") == torch.device("cpu")
    assert get_device("auto").type in ("mps", "cpu")
    if torch.backends.mps.is_available():
        assert get_device("auto").type == "mps" and get_device("mps").type == "mps"
    else:
        with pytest.raises(RuntimeError):
            get_device("mps")
    with pytest.raises(ValueError):
        get_device("bogus")


def test_set_seed_doc_mentions_action_space_seed():
    assert "env.reset(seed=seed)" in set_seed.__doc__
    assert "env.action_space.seed(seed)" in set_seed.__doc__
