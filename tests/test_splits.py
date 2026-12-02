"""Tests for src/splits.py with every feature set of src/features.py (issue #2).

Offline: `splits._load_raw` is monkeypatched with synthetic valid hourly OHLCV on a grid wide
enough for the longest warm-up (technical: 336 h) before train_start and for the eval period.
"""

import numpy as np
import pandas as pd
import pytest

from src import envs, splits
from src.features import FEATURE_SETS, warmup_hours
from src.splits import EVAL_END, EVAL_START

SETS = sorted(FEATURE_SETS)
NON_DEFAULT = [s for s in SETS if s != "default"]
GRID_START = pd.Timestamp("2026-03-01", tz="UTC")
GRID_END = pd.Timestamp("2026-10-01", tz="UTC")
TRAIN_START, VAL_START, VAL_END = (pd.Timestamp(s, tz="UTC") for s in ("2026-05-01", "2026-05-21", "2026-05-31"))
OHLCV = ["open", "high", "low", "close", "volume"]


def synthetic_ohlcv(seed=0, perturb_from=None):
    """Valid hourly OHLCV (+ date_close), index date_open (UTC); candles >= perturb_from are changed."""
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


def cfg_for(feature_set, **data_overrides):
    data = {"train_start": "2026-05-01", "val_start": "2026-05-21", "val_end": "2026-05-31",
            "feature_set": feature_set, "normalize": True}
    data.update(data_overrides)
    return {
        "data": data,
        "env": {"positions": [-1, 0, 0.5, 1, 2], "trading_fees": 0.0001, "borrow_interest_rate": 0.000003,
                "reward": "log_return", "windows": None, "max_episode_duration": "max"},
    }


def test_default_identical_to_stub(loader):
    """default through get_splits == the stub's output: notebook formulas on [train_start - 7 d, val_end),
    then a train-fitted z-score (ddof=1, std 0 -> 1). Same load range, so same cache files."""
    out = splits.get_splits(cfg_for("default"))
    load_start = TRAIN_START - pd.Timedelta(days=7)
    assert loader.calls == [(load_start, VAL_END)]

    raw = loader.frame.loc[(loader.frame.index >= load_start) & (loader.frame.index < VAL_END)].copy()
    names = ["feature_close", "feature_open", "feature_high", "feature_low", "feature_volume"]
    assert splits.feature_names(cfg_for("default")) == names
    raw["feature_close"] = raw["close"].pct_change()
    raw["feature_open"] = raw["open"] / raw["close"]
    raw["feature_high"] = raw["high"] / raw["close"]
    raw["feature_low"] = raw["low"] / raw["close"]
    raw["feature_volume"] = raw["volume"] / raw["volume"].rolling(7 * 24).max()
    full = raw.replace([np.inf, -np.inf], np.nan).dropna()
    expected = {"train": full.loc[(full.index >= TRAIN_START) & (full.index < VAL_START)].copy(),
                "val": full.loc[(full.index >= VAL_START) & (full.index < VAL_END)].copy()}
    mean = expected["train"][names].mean()
    std = expected["train"][names].std(ddof=1).replace(0.0, 1.0)
    for part in expected.values():
        part[names] = (part[names] - mean) / std

    assert set(out) == {"train", "val"}
    for name in ("train", "val"):
        pd.testing.assert_frame_equal(out[name], expected[name], check_exact=True)
        assert out[name].attrs["norm_stats"] == {"mean": mean.to_dict(), "std": std.to_dict()}
    assert out["train"].attrs["filled_hours"] == []


@pytest.mark.parametrize("feature_set", SETS)
def test_every_set_columns_warmup_and_validity(loader, feature_set):
    cfg = cfg_for(feature_set)
    out = splits.get_splits(cfg)
    names = splits.feature_names(cfg)
    assert loader.calls == [(TRAIN_START - max(pd.Timedelta(days=7), pd.Timedelta(hours=warmup_hours(feature_set))),
                             VAL_END)]
    for name, (start, end) in {"train": (TRAIN_START, VAL_START), "val": (VAL_START, VAL_END)}.items():
        part = out[name]
        assert [c for c in part.columns if c.startswith("feature_")] == names
        assert np.isfinite(part[names].to_numpy()).all()
        assert not part.isna().any().any()
        splits.validate_hourly(part, start, end, name)
    assert out["train"].index[0] == TRAIN_START


def test_unknown_feature_set_raises(loader):
    with pytest.raises(ValueError, match="unknown feature_set"):
        splits.feature_names(cfg_for("nope"))
    with pytest.raises(ValueError, match="unknown feature_set"):
        splits.get_splits(cfg_for("nope"))
    assert loader.calls == []


@pytest.mark.parametrize("feature_set", SETS)
def test_normalisation_fitted_on_train_only(loader, monkeypatch, feature_set):
    cfg = cfg_for(feature_set)
    names = splits.feature_names(cfg)
    out = splits.get_splits(cfg)
    np.testing.assert_allclose(out["train"][names].mean(), 0.0, atol=1e-10)
    assert out["val"].attrs["norm_stats"] == out["train"].attrs["norm_stats"]

    # change every candle from val_start on: the train-fitted stats and the train frame stay identical
    splits._build_splits.cache_clear()
    monkeypatch.setattr(splits, "_load_raw", FakeLoader(synthetic_ohlcv(perturb_from=VAL_START)))
    out2 = splits.get_splits(cfg)
    assert out2["train"].attrs["norm_stats"] == out["train"].attrs["norm_stats"]
    pd.testing.assert_frame_equal(out2["train"], out["train"], check_exact=True)
    assert not out2["val"][names].equals(out["val"][names])


@pytest.mark.parametrize("feature_set", SETS)
def test_include_eval_false_never_reaches_val_end(loader, feature_set):
    out = splits.get_splits(cfg_for(feature_set))
    assert set(out) == {"train", "val"}
    assert loader.calls and all(end <= VAL_END for _, end in loader.calls)
    assert all(part.index.max() < VAL_END for part in out.values())


@pytest.mark.parametrize("feature_set", NON_DEFAULT)
def test_include_eval_true_non_default(loader, feature_set):
    cfg = cfg_for(feature_set)
    names = splits.feature_names(cfg)
    out = splits.get_splits(cfg, include_eval=True)
    assert set(out) == {"train", "val", "eval"}
    assert out["eval"].index.equals(pd.date_range(EVAL_START, EVAL_END, freq="h", inclusive="left"))
    assert np.isfinite(out["eval"][names].to_numpy()).all()
    assert out["eval"].attrs["norm_stats"] == out["train"].attrs["norm_stats"]
    # stats are fitted on train only: identical to the include_eval=False run
    assert splits.get_splits(cfg)["train"].attrs["norm_stats"] == out["train"].attrs["norm_stats"]


@pytest.mark.parametrize("feature_set", NON_DEFAULT)
def test_make_env_obs_length(loader, tmp_path, feature_set):
    cfg = cfg_for(feature_set)
    n = len(splits.feature_names(cfg)) + 2
    for split in ("train", "val"):
        obs, _ = envs.make_env(cfg, split).reset(seed=0)
        assert obs.shape == (n,)
    path = tmp_path / "normalizer.json"
    splits.save_norm_stats(splits.get_splits(cfg)["train"].attrs["norm_stats"], path)
    obs, _ = envs.make_env(cfg_for(feature_set, normalizer_path=str(path)), "eval").reset(seed=0)
    assert obs.shape == (n,)


# --- optional data.clip (contract change on issues #1/#2) -------------------------------------

def _manual_zscore(cfg, include_eval=False):
    """The z-score computed independently from the normalize=false features (what main produced)."""
    names = splits.feature_names(cfg)
    raw_data = {k: v for k, v in cfg["data"].items() if k != "clip"}
    raw = splits.get_splits({**cfg, "data": {**raw_data, "normalize": False}}, include_eval=include_eval)
    mean = raw["train"][names].mean()
    std = raw["train"][names].std().replace(0.0, 1.0)
    for part in raw.values():
        part[names] = (part[names] - mean) / std
    return raw


@pytest.mark.parametrize("feature_set", SETS)
def test_clip_absent_or_null_unchanged(loader, feature_set):
    expected = _manual_zscore(cfg_for(feature_set))
    for cfg in (cfg_for(feature_set), cfg_for(feature_set, clip=None)):
        out = splits.get_splits(cfg)
        for name in ("train", "val"):
            pd.testing.assert_frame_equal(out[name], expected[name], check_exact=True)


@pytest.mark.parametrize("feature_set", SETS)
@pytest.mark.parametrize("clip", [1.0, 0.5, 1])
def test_clip_bounds_and_stats(loader, feature_set, clip):
    names = splits.feature_names(cfg_for(feature_set))
    plain = splits.get_splits(cfg_for(feature_set), include_eval=True)
    out = splits.get_splits(cfg_for(feature_set, clip=clip), include_eval=True)
    n_clipped = 0
    for name in ("train", "val", "eval"):
        before, after = plain[name][names], out[name][names]
        assert ((after >= -clip) & (after <= clip)).all().all()
        inside = (before >= -clip) & (before <= clip)
        pd.testing.assert_frame_equal(after[inside], before[inside], check_exact=True)  # unclipped values unchanged
        assert (after == np.sign(before) * clip)[~inside].all().all()  # clipped values sit on the bound
        n_clipped += int((~inside).to_numpy().sum())
        # non-feature columns untouched; stats fitted on the unclipped train features
        other = [c for c in out[name].columns if c not in names]
        pd.testing.assert_frame_equal(out[name][other], plain[name][other], check_exact=True)
        assert out[name].attrs["norm_stats"] == plain[name].attrs["norm_stats"]
    assert n_clipped > 0, "the clip must actually bite on this synthetic data"


@pytest.mark.parametrize("feature_set", SETS)
def test_clip_eval_env_matches_get_splits(loader, tmp_path, feature_set):
    cfg = cfg_for(feature_set, clip=0.5)
    names = splits.feature_names(cfg)
    expected = splits.get_splits(cfg, include_eval=True)["eval"][names]
    path = tmp_path / "normalizer.json"
    splits.save_norm_stats(splits.get_splits(cfg)["train"].attrs["norm_stats"], path)
    env = envs.make_env(cfg_for(feature_set, clip=0.5, normalizer_path=str(path)), "eval")
    obs, _ = env.reset(seed=0)
    feats = env.unwrapped._obs_array[:, :len(names)]
    np.testing.assert_array_equal(feats, expected.to_numpy(dtype=np.float32))
    np.testing.assert_array_equal(obs[:len(names)], expected.to_numpy(dtype=np.float32)[0])
    assert np.abs(feats).max() <= 0.5 and (np.abs(expected.to_numpy()) == 0.5).any()
    # normalizer.json format unchanged: mean/std only
    assert set(splits.load_norm_stats(path)) == {"mean", "std"}


BAD_CLIPS = [0, -1, "5", True, float("nan"), float("inf"), -float("inf")]


@pytest.mark.parametrize("clip", BAD_CLIPS)
def test_invalid_clip_raises_before_loading(loader, tmp_path, clip):
    with pytest.raises(ValueError, match="clip"):
        splits.get_splits(cfg_for("default", clip=clip))
    with pytest.raises(ValueError, match="clip"):
        splits.get_splits(cfg_for("default", clip=clip), include_eval=True)
    with pytest.raises(ValueError, match="clip"):
        envs.make_env(cfg_for("default", clip=clip, normalizer_path=str(tmp_path / "n.json")), "eval")
    assert loader.calls == []


@pytest.mark.parametrize("normalize_override", [{"normalize": False}, {}])
def test_clip_without_normalize_raises_before_loading(loader, tmp_path, normalize_override):
    cfg = cfg_for("default", clip=5)
    data = {k: v for k, v in cfg["data"].items() if k != "normalize"}
    cfg = {**cfg, "data": {**data, **normalize_override}}
    with pytest.raises(ValueError, match="normalize"):
        splits.get_splits(cfg)
    with pytest.raises(ValueError, match="normalize"):
        envs.make_env(cfg, "eval")
    assert loader.calls == []
