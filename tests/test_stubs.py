"""Tests for the fallback stubs src/splits.py, src/envs.py, src/metrics.py (issue #1).

Offline: `splits._load_raw` is monkeypatched with a synthetic hourly OHLCV frame.
The single `network` test downloads real data and is deselected by default.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import envs, metrics, splits
from src.splits import EVAL_END, EVAL_START

ROOT = Path(__file__).resolve().parent.parent
GRID_START = pd.Timestamp("2025-08-01", tz="UTC")
GRID_END = pd.Timestamp("2026-10-01", tz="UTC")


def synthetic_ohlcv(seed=0, perturb_from=None):
    """Hourly OHLCV on a fixed grid (valid OHLC relations, positive prices).

    If perturb_from is given, every candle at or after it is changed (different scale and noise).
    """
    idx = pd.date_range(GRID_START, GRID_END, freq="h", inclusive="left", name="date_open")
    rng = np.random.default_rng(seed)
    n = len(idx)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, n))
    volume = rng.uniform(10, 1000, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    if perturb_from is not None:
        late = df.index >= perturb_from
        df.loc[late, ["open", "high", "low", "close"]] *= 3.0
        df.loc[late, "volume"] = np.random.default_rng(seed + 1).uniform(1, 5000, late.sum())
    df["date_close"] = df.index + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    return df


class FakeLoader:
    """Replaces splits._load_raw and records every requested range."""

    def __init__(self, frame):
        self.frame = frame
        self.calls = []

    def __call__(self, start, end):
        self.calls.append((start, end))
        return self.frame.loc[(self.frame.index >= start) & (self.frame.index < end)].copy()


@pytest.fixture
def loader(monkeypatch):
    splits._build_splits.cache_clear()
    fake = FakeLoader(synthetic_ohlcv())
    monkeypatch.setattr(splits, "_load_raw", fake)
    yield fake
    splits._build_splits.cache_clear()


def small_cfg(**data_overrides):
    data = {"train_start": "2026-05-01", "val_start": "2026-05-21", "val_end": "2026-05-31",
            "feature_set": "default", "normalize": True}
    data.update(data_overrides)
    return {
        "data": data,
        "env": {"positions": [-1, 0, 0.5, 1, 2], "trading_fees": 0.0001, "borrow_interest_rate": 0.000003,
                "reward": "log_return", "windows": None, "max_episode_duration": "max"},
    }


def ts(s):
    return pd.Timestamp(s, tz="UTC")


class ConstantAgent:
    def __init__(self, action):
        self.action = action

    def choose_action_eval(self, state):
        return self.action


# 1
def test_no_eval_never_loads_past_val_end(loader):
    cfg = small_cfg()
    out = splits.get_splits(cfg)
    assert set(out) == {"train", "val"}
    val_end = ts(cfg["data"]["val_end"])
    assert loader.calls, "loader was not called"
    for start, end in loader.calls:
        assert end <= val_end and start < val_end
    for part in out.values():
        assert part.index.max() < val_end <= EVAL_START


# 2
def test_include_eval_adds_eval_split(loader):
    out = splits.get_splits(small_cfg(), include_eval=True)
    assert set(out) == {"train", "val", "eval"}
    expected = pd.date_range(EVAL_START, EVAL_END, freq="h", inclusive="left")
    assert out["eval"].index.equals(expected)


# 3
def test_splits_contiguous_hourly_and_warmup_dropped(loader):
    cfg = small_cfg()
    out = splits.get_splits(cfg)
    train, val = out["train"], out["val"]
    assert train.index.equals(pd.date_range(ts("2026-05-01"), ts("2026-05-21"), freq="h", inclusive="left"))
    assert val.index.equals(pd.date_range(ts("2026-05-21"), ts("2026-05-31"), freq="h", inclusive="left"))
    assert train.index.max() + pd.Timedelta(hours=1) == val.index.min()
    assert train.index.intersection(val.index).empty
    # warm-up was loaded (7 days before train_start) but is not in any split
    assert min(s for s, _ in loader.calls) == ts("2026-05-01") - pd.Timedelta(days=7)
    assert train.index.min() == ts("2026-05-01")
    for part in out.values():
        assert not part.isna().any().any()


# 4
def test_default_features_match_notebook(loader):
    cfg = small_cfg(normalize=False)
    out = splits.get_splits(cfg, include_eval=True)
    raw = loader.frame
    expected = pd.DataFrame({
        "feature_close": raw["close"].pct_change(),
        "feature_open": raw["open"] / raw["close"],
        "feature_high": raw["high"] / raw["close"],
        "feature_low": raw["low"] / raw["close"],
        "feature_volume": raw["volume"] / raw["volume"].rolling(7 * 24).max(),
    })
    assert splits.feature_names(cfg) == list(expected.columns)
    for part in out.values():
        pd.testing.assert_frame_equal(part[list(expected.columns)], expected.loc[part.index])
        pd.testing.assert_frame_equal(part[["open", "high", "low", "close", "volume"]],
                                      raw.loc[part.index, ["open", "high", "low", "close", "volume"]])


# 5
def test_normalisation_fitted_on_train_only(loader, monkeypatch):
    cfg = small_cfg()
    names = splits.feature_names(cfg)
    out = splits.get_splits(cfg, include_eval=True)
    train = out["train"][names]
    np.testing.assert_allclose(train.mean(), 0.0, atol=1e-10)
    np.testing.assert_allclose(train.std(), 1.0, atol=1e-10)
    stats = out["train"].attrs["norm_stats"]
    assert out["val"].attrs["norm_stats"] == stats == out["eval"].attrs["norm_stats"]
    assert not np.allclose(out["val"][names].mean(), 0.0, atol=1e-3)  # val is not re-fitted

    # Change every candle from val_start on: train-fitted stats and train features stay identical.
    splits._build_splits.cache_clear()
    monkeypatch.setattr(splits, "_load_raw", FakeLoader(synthetic_ohlcv(perturb_from=ts("2026-05-21"))))
    out2 = splits.get_splits(cfg, include_eval=True)
    assert out2["train"].attrs["norm_stats"] == stats
    pd.testing.assert_frame_equal(out2["train"], out["train"])
    assert not out2["val"]["close"].equals(out["val"]["close"])


# 6
@pytest.mark.parametrize("overrides", [
    {"val_end": "2026-08-18"},                                   # val_end > EVAL_START
    {"train_start": "2026-05-21"},                               # train_start == val_start
    {"train_start": "2026-05-25"},                               # train_start > val_start
    {"val_start": "2026-05-31"},                                 # val_start == val_end
    {"feature_set": "momentum"},                                 # unsupported in the stub
])
def test_invalid_configs_raise(loader, overrides):
    with pytest.raises(ValueError):
        splits.get_splits(small_cfg(**overrides))
    assert not any(end > EVAL_START for _, end in loader.calls)


def test_val_end_equal_eval_start_is_allowed(loader):
    out = splits.get_splits(small_cfg(val_start="2026-08-07", val_end="2026-08-17"))
    assert out["val"].index.max() == EVAL_START - pd.Timedelta(hours=1)
    assert all(end <= EVAL_START for _, end in loader.calls)


# 7
def test_make_env_obs_shape_and_reward(loader):
    cfg = small_cfg()
    env = envs.make_env(cfg, "train")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (len(splits.feature_names(cfg)) + 2,)
    rng = np.random.default_rng(0)
    rewards = []
    for _ in range(50):
        obs, reward, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
        rewards.append(reward)
        assert not (terminated or truncated)
    pv = np.asarray(env.unwrapped.historical_info["portfolio_valuation"], dtype=float)
    np.testing.assert_allclose(rewards, np.log(pv[1:] / pv[:-1]), rtol=0, atol=1e-12)
    assert np.std(rewards) > 0
    with pytest.raises(ValueError):
        envs.make_env(cfg, "test")
    assert all(end <= ts("2026-05-31") for _, end in loader.calls)


# 8
@pytest.mark.parametrize("action", [0, 1, 3, 4])
def test_compute_metrics_matches_env_get_metrics(loader, action):
    env = envs.make_env(small_cfg(), "val")
    history = metrics.run_episode(ConstantAgent(action), env, seed=0)
    assert len(history) == 10 * 24  # reset row + one row per step until the last candle
    assert {"portfolio_valuation", "data_close", "position", "reward"} <= set(history.columns)
    m = metrics.compute_metrics(history)
    assert set(m) == set(metrics.METRIC_KEYS)
    env_m = env.unwrapped.get_metrics()
    port = float(env_m["Portfolio Return"].strip("%")) / 100
    market = float(env_m["Market Return"].strip("%")) / 100
    # get_metrics rounds to 0.01 %, compute_metrics does not
    assert m["portfolio_return"] == pytest.approx(port, abs=5e-5 + 1e-12)
    assert m["market_return"] == pytest.approx(market, abs=5e-5 + 1e-12)
    assert m["excess_return"] == pytest.approx(m["portfolio_return"] - m["market_return"])


# 9
def test_baseline_config_works_with_get_splits(loader):
    cfg = yaml.safe_load((ROOT / "configs" / "dqn_baseline.yaml").read_text())
    for key in ("name", "parent", "change", "group", "data", "env", "agent", "train", "seeds"):
        assert key in cfg
    assert cfg["seeds"] == [0, 1, 2, 3, 4]
    out = splits.get_splits(cfg)
    assert set(out) == {"train", "val"}
    assert out["train"].index.min() == ts("2025-08-17") and out["val"].index.min() == ts("2026-06-17")
    assert out["val"].index.max() == EVAL_START - pd.Timedelta(hours=1)
    assert all(end <= EVAL_START for _, end in loader.calls)
    env = envs.make_env(cfg, "val")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (len(splits.feature_names(cfg)) + 2,)


@pytest.mark.network
def test_real_data_train_val():
    splits._build_splits.cache_clear()
    cfg = yaml.safe_load((ROOT / "configs" / "dqn_baseline.yaml").read_text())
    out = splits.get_splits(cfg)
    assert set(out) == {"train", "val"}
    bounds = {"train": ("2025-08-17", "2026-06-17"), "val": ("2026-06-17", "2026-08-17")}
    for name, part in out.items():
        splits.validate_hourly(part, ts(bounds[name][0]), ts(bounds[name][1]), name)
        assert part.index.max() < EVAL_START


@pytest.mark.parametrize("order", [(True, False), (False, True)])
def test_cache_never_serves_eval_result_without_include_eval(loader, order):
    cfg = small_cfg()
    val_end = ts(cfg["data"]["val_end"])
    for include_eval in order:  # no cache_clear in between
        n_calls = len(loader.calls)
        out = splits.get_splits(cfg, include_eval=include_eval)
        new_calls = loader.calls[n_calls:]
        if include_eval:
            assert set(out) == {"train", "val", "eval"}
            assert [end for _, end in new_calls] == [EVAL_END]
        else:
            assert set(out) == {"train", "val"}
            assert all(part.index.max() < val_end for part in out.values())
            assert [end for _, end in new_calls] == [val_end]


# --- initial position per split ------------------------------------------------------------

def initial_position(env, seed):
    np.random.seed(seed)  # the library draws the random initial position from the global np.random
    env.reset(seed=seed)
    return env.unwrapped.historical_info["position", 0]


def test_val_starts_flat_train_random(loader):
    cfg = small_cfg()
    val_env, train_env = envs.make_env(cfg, "val"), envs.make_env(cfg, "train")
    seeds = range(10)
    assert [initial_position(val_env, s) for s in seeds] == [0] * len(seeds)
    for _ in range(3):  # repeated resets without reseeding
        val_env.reset()
        assert val_env.unwrapped.historical_info["position", 0] == 0
    assert len({initial_position(train_env, s) for s in seeds}) > 1


def test_val_without_flat_position_raises(loader):
    cfg = small_cfg()
    cfg["env"]["positions"] = [-1, 0.5, 1]
    with pytest.raises(ValueError):
        envs.make_env(cfg, "val")
    envs.make_env(cfg, "train")  # train keeps the random start, 0 not required


# --- eval normalisation from the saved normalizer.json ---------------------------------------

def eval_obs(env):
    """Feature columns (float64) the env builds its observations from, one row per eval candle."""
    return env.unwrapped.df[splits.feature_names(small_cfg())].to_numpy()


def test_eval_uses_saved_normalizer_json(loader, tmp_path):
    cfg = small_cfg()
    names = splits.feature_names(cfg)
    train_stats = splits.get_splits(cfg)["train"].attrs["norm_stats"]
    raw_eval = splits.get_splits(small_cfg(normalize=False), include_eval=True)["eval"][names]
    n_calls = len(loader.calls)

    # deliberately different stats: the env must use the JSON, not the in-process train stats
    fake = {"mean": {k: v + 1.0 for k, v in train_stats["mean"].items()},
            "std": {k: v * 2.0 for k, v in train_stats["std"].items()}}
    path = tmp_path / "normalizer.json"
    splits.save_norm_stats(fake, path)
    assert splits.load_norm_stats(path) == fake
    env = envs.make_env(small_cfg(normalizer_path=str(path)), "eval")
    expected = (raw_eval - pd.Series(fake["mean"])) / pd.Series(fake["std"])
    np.testing.assert_allclose(eval_obs(env), expected[names].to_numpy(), rtol=1e-12, atol=1e-12)
    in_process = splits.get_splits(cfg, include_eval=True)["eval"][names].to_numpy()
    assert not np.allclose(eval_obs(env), in_process)
    obs, _ = env.reset(seed=0)  # observations are these features cast to float32
    np.testing.assert_allclose(obs[: len(names)], expected[names].to_numpy()[0], rtol=1e-6)
    np.testing.assert_allclose(env.unwrapped._obs_array[:, : len(names)], expected[names].to_numpy(), rtol=1e-6)

    # the real train-fitted stats saved to JSON -> the train-fitted normalisation
    splits.save_norm_stats(train_stats, path)
    env = envs.make_env(small_cfg(normalizer_path=str(path)), "eval")
    np.testing.assert_allclose(eval_obs(env), in_process, rtol=1e-12, atol=1e-12)
    assert all(end == EVAL_END for _, end in loader.calls[n_calls:])


def test_eval_normalizer_path_required_and_checked(loader, tmp_path):
    with pytest.raises(ValueError, match="normalizer_path"):
        envs.make_env(small_cfg(), "eval")
    stats = {"mean": {"feature_close": 0.0}, "std": {"feature_close": 1.0}}
    path = tmp_path / "normalizer.json"
    splits.save_norm_stats(stats, path)
    with pytest.raises(ValueError, match="do not match"):
        envs.make_env(small_cfg(normalizer_path=str(path)), "eval")
    assert not loader.calls  # validation fails before any data is loaded
    envs.make_env(small_cfg(normalize=False), "eval")  # no normalizer needed without normalize


def test_train_val_envs_never_load_eval(loader, tmp_path):
    cfg = small_cfg(normalizer_path=str(tmp_path / "unused.json"))
    for split in ("train", "val"):
        envs.make_env(cfg, split)
    assert all(end <= ts(cfg["data"]["val_end"]) for _, end in loader.calls)


# --- normaliser JSON validation ---------------------------------------------------------------

INVALID_NORM_STATS = [
    {"mean": {"feature_close": 0.0}, "std": {"feature_close": 0.0}},            # std == 0
    {"mean": {"feature_close": 0.0}, "std": {"feature_close": -1.0}},           # std < 0
    {"mean": {"feature_close": float("nan")}, "std": {"feature_close": 1.0}},   # non-finite
    {"mean": {"feature_close": float("inf")}, "std": {"feature_close": 1.0}},
    {"mean": {"feature_close": "0.1"}, "std": {"feature_close": 1.0}},          # not a number
    {"mean": [0.0], "std": {"feature_close": 1.0}},                             # malformed section
    {"mean": {}, "std": {}},                                                    # empty
    {"mean": {"feature_close": 0.0}},                                           # missing key
]


@pytest.mark.parametrize("bad", INVALID_NORM_STATS)
def test_load_norm_stats_rejects_invalid(tmp_path, bad):
    path = tmp_path / "normalizer.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        splits.load_norm_stats(path)


@pytest.mark.parametrize("bad", INVALID_NORM_STATS)
def test_save_norm_stats_rejects_invalid_without_writing(tmp_path, bad):
    path = tmp_path / "sub" / "normalizer.json"
    with pytest.raises(ValueError):
        splits.save_norm_stats(bad, path)
    assert not path.exists()
    assert not path.parent.exists()  # validation runs before the directory is created

    valid = {"mean": {"feature_close": 0.5}, "std": {"feature_close": 2.0}}
    splits.save_norm_stats(valid, path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        splits.save_norm_stats(bad, path)
    assert path.read_bytes() == before
    assert splits.load_norm_stats(path) == valid


def test_save_norm_stats_accepts_numpy_and_int_values(tmp_path):
    stats = {"mean": {"a": np.float32(0.25), "b": np.float64(-1.5), "c": np.int64(3), "d": 2},
             "std": {"a": np.float32(0.5), "b": np.float64(2.0), "c": np.int64(4), "d": 1}}
    path = tmp_path / "normalizer.json"
    splits.save_norm_stats(stats, path)
    loaded = splits.load_norm_stats(path)
    assert loaded == {"mean": {"a": 0.25, "b": -1.5, "c": 3.0, "d": 2.0},
                      "std": {"a": 0.5, "b": 2.0, "c": 4.0, "d": 1.0}}
    assert all(type(v) is float for section in loaded.values() for v in section.values())


def test_eval_rejects_zero_std_normalizer(loader, tmp_path):
    names = splits.feature_names(small_cfg())
    path = tmp_path / "normalizer.json"
    # written directly: save_norm_stats itself refuses std == 0
    path.write_text(json.dumps({"mean": {n: 0.0 for n in names}, "std": {n: 0.0 for n in names}}))
    with pytest.raises(ValueError, match="std"):
        envs.make_env(small_cfg(normalizer_path=str(path)), "eval")
    assert not loader.calls


# --- max_episode_duration applies to train only ----------------------------------------------

def episode_length_and_start(env, seed):
    np.random.seed(seed)
    env.reset(seed=seed)
    steps, done = 0, False
    while not done:
        _, _, terminated, truncated, _ = env.step(1)
        steps += 1
        done = terminated or truncated
    hist = env.unwrapped.historical_info
    assert len(hist) == steps + 1  # reset row + one row per step
    return len(hist), hist["idx", 0]


def test_max_episode_duration_only_for_train(loader, tmp_path):
    cfg = small_cfg(normalizer_path=str(tmp_path / "normalizer.json"))
    cfg["env"]["max_episode_duration"] = 48
    train = [episode_length_and_start(envs.make_env(cfg, "train"), s) for s in range(5)]
    # library truncates at _step >= max_episode_duration - 1: 48 history rows (reset + 47 steps)
    assert {n for n, _ in train} == {48}
    assert len({start for _, start in train}) > 1

    val_env = envs.make_env(cfg, "val")
    n_val = len(splits.get_splits(cfg)["val"])
    for seed in range(3):
        assert episode_length_and_start(val_env, seed) == (n_val, 0)

    splits.save_norm_stats(splits.get_splits(cfg)["train"].attrs["norm_stats"], cfg["data"]["normalizer_path"])
    eval_env = envs.make_env(cfg, "eval")
    assert eval_env.unwrapped.max_episode_duration == "max"
    assert episode_length_and_start(eval_env, 0) == (len(eval_env.unwrapped.df), 0)


# --- known gaps (Binance outages): one flat candle per allow-listed missing hour ---------------

GAP = ts("2026-05-10 13:00")  # inside small_cfg()'s train split


@pytest.fixture
def downloader(monkeypatch, tmp_path):
    """Real _load_raw over a fake _download (synthetic data with chosen hours removed), cache in tmp."""
    splits._build_splits.cache_clear()
    monkeypatch.setattr(splits, "DATA_DIR", tmp_path / "data")
    state = {"drop": [], "calls": 0}

    def fake_download(start, end):
        state["calls"] += 1
        df = synthetic_ohlcv()
        df = df.loc[(df.index >= start) & (df.index < end)]
        return df.drop(index=[t for t in state["drop"] if t in df.index])

    monkeypatch.setattr(splits, "_download", fake_download)
    yield state
    splits._build_splits.cache_clear()


def test_known_gap_filled_with_flat_candle_and_recorded(downloader, monkeypatch, capsys):
    monkeypatch.setattr(splits, "KNOWN_GAPS", frozenset({GAP}))
    downloader["drop"] = [GAP]
    raw = splits._load_raw(ts("2026-04-24"), ts("2026-05-31"))
    prev_close = synthetic_ohlcv().loc[GAP - pd.Timedelta(hours=1), "close"]
    row = raw.loc[GAP]
    assert row["open"] == row["high"] == row["low"] == row["close"] == prev_close and row["volume"] == 0
    assert row["date_close"] == GAP + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    assert raw.attrs["filled_hours"] == [GAP.isoformat()]
    assert f"filled known gap {GAP.isoformat()}" in capsys.readouterr().out
    others = raw.drop(index=GAP)  # every other candle untouched
    ref = synthetic_ohlcv()
    pd.testing.assert_frame_equal(others, ref.loc[others.index], check_freq=False)

    # cached with the record; a second load does not download again
    again = splits._load_raw(ts("2026-04-24"), ts("2026-05-31"))
    assert downloader["calls"] == 1 and again.attrs["filled_hours"] == [GAP.isoformat()]
    pd.testing.assert_frame_equal(again, raw)
    # cache without attrs (e.g. older pandas): recomputed from the flat zero-volume allow-listed row
    path = next((splits.DATA_DIR).glob("*.pkl"))
    stripped = pd.read_pickle(path)
    stripped.attrs = {}
    stripped.to_pickle(path)
    assert splits._load_raw(ts("2026-04-24"), ts("2026-05-31")).attrs["filled_hours"] == [GAP.isoformat()]

    s = splits.get_splits(small_cfg())  # recorded on the train split only
    assert s["train"].attrs["filled_hours"] == [GAP.isoformat()]
    assert "filled_hours" not in s["val"].attrs


def test_unknown_missing_hour_still_raises(downloader, monkeypatch):
    monkeypatch.setattr(splits, "KNOWN_GAPS", frozenset({GAP}))
    other = GAP + pd.Timedelta(hours=5)
    downloader["drop"] = [other]
    with pytest.raises(ValueError, match="missing=1"):
        splits._load_raw(ts("2026-04-24"), ts("2026-05-31"))
    downloader["drop"] = [GAP, other]  # an unknown gap disables filling altogether
    with pytest.raises(ValueError, match="missing=2"):
        splits._load_raw(ts("2026-04-24"), ts("2026-05-31"))
    assert not list((splits.DATA_DIR).glob("*.pkl"))  # nothing cached


def test_known_gap_in_val_or_eval_raises(downloader, monkeypatch):
    in_val = ts("2026-05-25 13:00")  # small_cfg val: 2026-05-21 -> 2026-05-31
    monkeypatch.setattr(splits, "KNOWN_GAPS", frozenset({in_val}))
    downloader["drop"] = [in_val]
    with pytest.raises(ValueError, match="only touch training data"):
        splits.get_splits(small_cfg())
    in_eval = EVAL_START + pd.Timedelta(hours=3)
    monkeypatch.setattr(splits, "KNOWN_GAPS", frozenset({in_eval}))
    downloader["drop"] = [in_eval]
    with pytest.raises(ValueError, match="eval period"):
        splits._load_raw(ts("2026-08-10"), EVAL_END)


def test_no_gap_means_no_filled_hours(downloader):
    raw = splits._load_raw(ts("2026-04-24"), ts("2026-05-31"))
    assert raw.attrs["filled_hours"] == []
    pd.testing.assert_frame_equal(raw, synthetic_ohlcv().loc[raw.index], check_freq=False)
    assert splits.get_splits(small_cfg())["train"].attrs["filled_hours"] == []


@pytest.mark.parametrize("name", ["dqn_dueling", "dqn_dueling_train2y"])
def test_real_1y_2y_ranges_have_no_known_gap(name):
    cfg = yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())
    start = pd.Timestamp(str(cfg["data"]["train_start"]), tz="UTC") - splits.WARMUP
    end = pd.Timestamp(str(cfg["data"]["val_end"]), tz="UTC")
    assert not [t for t in splits.KNOWN_GAPS if start <= t < end]
