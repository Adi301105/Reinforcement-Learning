"""Tests for src/features.py (issue #2, Features and normalisation). Offline: synthetic hourly OHLCV."""

import json

import numpy as np
import pandas as pd
import pytest

from src import features, splits
from src.features import (DEFAULT_COLUMNS, FEATURE_SETS, Normalizer, build_features, feature_columns,
                          load_norm_stats, save_norm_stats, warmup_hours)

SETS = sorted(FEATURE_SETS)
START = pd.Timestamp("2026-01-01", tz="UTC")


def synthetic(start=START, hours=1500, seed=0):
    """Valid hourly OHLCV (+ date_close), index date_open (UTC), like src.data.load_ohlcv."""
    idx = pd.date_range(start, periods=hours, freq="h", name="date_open")
    rng = np.random.default_rng(seed)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.005, hours)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, hours))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, hours))
    volume = rng.uniform(10, 1000, hours)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
    df["date_close"] = df.index + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    return df


@pytest.fixture(scope="module")
def raw():
    return synthetic()


# --- feature sets ------------------------------------------------------------------------------

def test_default_is_bit_identical_to_stub(raw):
    ours = build_features(raw, "default")
    stub = splits._default_features(raw)
    pd.testing.assert_frame_equal(ours, stub, check_exact=True)
    assert list(features.DEFAULT_COLUMNS) == list(splits.DEFAULT_FEATURES)


@pytest.mark.parametrize("name", SETS)
def test_columns_and_order(raw, name):
    out = build_features(raw, name)
    cols = feature_columns(name)
    assert cols[:5] == DEFAULT_COLUMNS
    assert [c for c in out.columns if c.startswith("feature_")] == cols
    assert list(out.columns[:6]) == ["open", "high", "low", "close", "volume", "date_close"]
    assert len(cols) == len(set(cols))
    # each set = default + one group: its default columns equal the default set's values
    pd.testing.assert_frame_equal(out[DEFAULT_COLUMNS], build_features(raw, "default").loc[out.index, DEFAULT_COLUMNS])


@pytest.mark.parametrize("name", SETS)
def test_no_nan_or_inf_and_raw_untouched(raw, name):
    before = raw.copy()
    out = build_features(raw, name)
    values = out[feature_columns(name)].to_numpy()
    assert np.isfinite(values).all()
    assert out.index.is_monotonic_increasing and not out.index.has_duplicates
    # warm-up rows dropped at the start only: the remaining rows are contiguous hours
    assert (out.index == pd.date_range(out.index[0], raw.index[-1], freq="h")).all()
    pd.testing.assert_frame_equal(raw, before)


def test_value_ranges(raw):
    tech = build_features(raw, "technical")
    assert tech["feature_rsi_14"].between(-1, 1).all()
    t = build_features(raw, "time")
    for col in ("feature_hour_sin", "feature_hour_cos", "feature_dow_sin", "feature_dow_cos"):
        assert t[col].between(-1, 1).all()
    row = t.loc[pd.Timestamp("2026-01-12 06:00", tz="UTC")]  # a Monday, 06:00 UTC
    np.testing.assert_allclose([row.feature_hour_sin, row.feature_hour_cos], [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose([row.feature_dow_sin, row.feature_dow_cos], [0.0, 1.0], atol=1e-12)


def test_returns_vol_formulas(raw):
    out = build_features(raw, "returns_vol")
    t = out.index[100]
    log_close = np.log(raw["close"])
    i = raw.index.get_loc(t)
    np.testing.assert_allclose(out.at[t, "feature_logret_24h"], log_close.iloc[i] - log_close.iloc[i - 24], rtol=1e-12)
    hourly = np.diff(log_close.to_numpy()[i - 24: i + 1])
    np.testing.assert_allclose(out.at[t, "feature_vol_24h"], hourly.std(ddof=1), rtol=1e-10)


def test_unknown_set_lists_valid_names(raw):
    for fn in (lambda: build_features(raw, "nope"), lambda: feature_columns("nope"), lambda: warmup_hours("nope")):
        with pytest.raises(ValueError, match="default.*returns_vol.*technical.*time"):
            fn()


def test_missing_ohlcv_column_raises(raw):
    with pytest.raises(ValueError, match="close"):
        build_features(raw.drop(columns="close"), "default")


# --- causality ---------------------------------------------------------------------------------

def _assert_causal(raw, name, n=12, seed=1):
    full = build_features(raw, name)
    rng = np.random.default_rng(seed)
    cols = feature_columns(name)
    # always check the first valid rows too: a back-fill leak only shows there
    stamps = list(full.index[:5]) + list(rng.choice(full.index[5:-1], size=n, replace=False))
    for t in stamps:
        truncated = build_features(raw.loc[:t], name)
        assert len(truncated) and truncated.index[-1] == t, f"{name}: row {t} not computable from the past alone"
        np.testing.assert_allclose(truncated.loc[t, cols].to_numpy(float), full.loc[t, cols].to_numpy(float),
                                   rtol=1e-12, atol=1e-14, err_msg=f"{name} at {t}")


@pytest.mark.parametrize("name", SETS)
def test_features_are_causal(raw, name):
    _assert_causal(raw, name)


@pytest.mark.parametrize("name", SETS)
def test_future_rows_do_not_change_past_features(raw, name):
    cut = raw.index[900]
    perturbed = raw.copy()
    perturbed.loc[perturbed.index > cut, ["open", "high", "low", "close"]] *= 1.5
    perturbed.loc[perturbed.index > cut, "volume"] *= 3
    a, b = build_features(raw, name), build_features(perturbed, name)
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut], check_exact=True)


def test_causality_check_detects_a_leak(raw, monkeypatch):
    """The check has teeth: a centred rolling mean (looks ahead) fails it."""
    def leaky(df):
        df = features._default(df)
        df["feature_leak"] = df["close"].rolling(5, center=True, min_periods=1).mean()  # no NaN: fails on values
        return df
    monkeypatch.setitem(features.FEATURE_SETS, "leaky", leaky)
    monkeypatch.setitem(features._GROUP_COLUMNS, "leaky", ["feature_leak"])
    with pytest.raises(AssertionError):
        _assert_causal(raw, "leaky")


def test_causality_check_detects_a_backfill_leak(raw, monkeypatch):
    """A back-filled warm-up (early rows copy a later value) fails the check on the first rows."""
    def leaky(df):
        df = features._default(df.copy())
        # 336-h window back-filled into rows 167..335, which are otherwise valid
        df["feature_leak"] = df["volume"].rolling(336).max().bfill()
        return df
    monkeypatch.setitem(features.FEATURE_SETS, "leaky", leaky)
    monkeypatch.setitem(features._GROUP_COLUMNS, "leaky", ["feature_leak"])
    with pytest.raises(AssertionError):
        _assert_causal(raw, "leaky")


# --- warm-up -----------------------------------------------------------------------------------

@pytest.mark.parametrize("name", SETS)
def test_warmup_hours_is_enough(raw, name):
    start = raw.index[400]
    hist = raw.loc[start - pd.Timedelta(hours=warmup_hours(name)):]
    assert hist.index[0] == start - pd.Timedelta(hours=warmup_hours(name))
    out = build_features(hist, name)
    # the start row survives the NaN drop (default needs only 167 h, so a row before it may survive too)
    assert out.index[0] <= start and start in out.index
    assert np.isfinite(out.loc[start, feature_columns(name)].to_numpy(float)).all()


def test_warmup_values():
    assert warmup_hours("default") == 168  # the notebook's 7 days
    assert warmup_hours("returns_vol") == 168
    assert warmup_hours("time") == 168
    assert warmup_hours("technical") >= 10 * 26


def test_returns_vol_warmup_is_tight(raw):
    """168-h log return and 168-h std of 1-h returns: one hour less and the start row is dropped."""
    start = raw.index[400]
    out = build_features(raw.loc[start - pd.Timedelta(hours=167):], "returns_vol")
    assert out.index[0] == start + pd.Timedelta(hours=1)


def test_technical_warmup_makes_ewm_start_irrelevant(raw):
    """With warmup_hours of history the EWM features at the start match those from a much longer history."""
    start = raw.index[1200]
    short = build_features(raw.loc[start - pd.Timedelta(hours=warmup_hours("technical")):], "technical")
    long_ = build_features(raw, "technical")
    cols = feature_columns("technical")
    np.testing.assert_allclose(short.loc[start, cols].to_numpy(float), long_.loc[start, cols].to_numpy(float),
                               rtol=1e-8, atol=1e-10)


# --- Normalizer --------------------------------------------------------------------------------

def _train_val(raw, name="default"):
    df = build_features(raw, name)
    cut = df.index[800]
    return df.loc[df.index < cut].copy(), df.loc[df.index >= cut].copy()


@pytest.mark.parametrize("name", SETS)
def test_stats_depend_only_on_train_rows(raw, name):
    train, val = _train_val(raw, name)
    norm = Normalizer().fit(train)
    assert list(norm.stats["mean"]) == feature_columns(name)
    expected_mean = train[feature_columns(name)].mean()
    np.testing.assert_array_equal(pd.Series(norm.stats["mean"]).to_numpy(), expected_mean.to_numpy())

    # perturbing the val period in the RAW data, then rebuilding features and refitting on the train
    # rows, changes nothing in the fitted stats
    perturbed = raw.copy()
    later = perturbed.index >= val.index[0]
    perturbed.loc[later, ["open", "high", "low", "close"]] *= 2.0
    perturbed.loc[later, "volume"] *= 5
    train_p, val_p = _train_val(perturbed, name)
    pd.testing.assert_index_equal(train_p.index, train.index)
    assert Normalizer().fit(train_p).stats == norm.stats
    val2 = val.copy()
    val2[feature_columns(name)] = val2[feature_columns(name)] * 7 + 3
    # fitting on train + val gives different stats (the check above is not vacuous)
    assert Normalizer().fit(pd.concat([train, val2])).stats != norm.stats

    # val is transformed with the train stats
    out = norm.transform(val)
    cols = feature_columns(name)
    expected = (val[cols] - expected_mean) / train[cols].std().replace(0.0, 1.0)
    np.testing.assert_array_equal(out[cols].to_numpy(), expected.to_numpy())


def test_matches_stub_zscore(raw, monkeypatch):
    """Same stats and same normalised values as the stub's get_splits(normalize=True)."""
    data = synthetic(pd.Timestamp("2026-03-01", tz="UTC"), hours=24 * 40)
    monkeypatch.setattr(splits, "_load_raw", lambda start, end: data.loc[(data.index >= start) & (data.index < end)])
    splits._build_splits.cache_clear()
    cfg = {"data": {"train_start": "2026-03-08", "val_start": "2026-03-30", "val_end": "2026-04-10",
                    "feature_set": "default", "normalize": True}}
    cfg_raw = {"data": {**cfg["data"], "normalize": False}}
    try:
        stub = splits.get_splits(cfg)
        plain = splits.get_splits(cfg_raw)
    finally:
        splits._build_splits.cache_clear()
    norm = Normalizer().fit(plain["train"])
    assert norm.stats == stub["train"].attrs["norm_stats"]
    for part in ("train", "val"):
        pd.testing.assert_frame_equal(norm.transform(plain[part]), stub[part], check_exact=True)


def test_constant_feature_gets_std_one(raw):
    train, _ = _train_val(raw)
    train["feature_open"] = 1.0
    norm = Normalizer().fit(train)
    assert norm.stats["std"]["feature_open"] == 1.0
    assert (norm.transform(train)["feature_open"] == 0.0).all()


def test_save_load_round_trip_and_exact_json(raw, tmp_path):
    train, val = _train_val(raw, "technical")
    norm = Normalizer().fit(train)
    path = tmp_path / "run" / "normalizer.json"
    norm.save(path)
    on_disk = json.loads(path.read_text())
    assert set(on_disk) == {"mean", "std"}
    assert list(on_disk["mean"]) == feature_columns("technical") == list(on_disk["std"])
    assert on_disk == norm.stats
    assert load_norm_stats(path) == norm.stats  # the stub's reader accepts it
    loaded = Normalizer.load(path)
    assert loaded.stats == norm.stats
    pd.testing.assert_frame_equal(loaded.transform(val), norm.transform(val), check_exact=True)
    # a file written by save_norm_stats (the stub's writer) loads too
    path2 = tmp_path / "stub.json"
    save_norm_stats(norm.stats, path2)
    assert Normalizer.load(path2).stats == norm.stats
    assert Normalizer.from_stats(norm.stats).stats == norm.stats


def test_splits_reexports_the_helpers():
    assert splits.save_norm_stats is features.save_norm_stats
    assert splits.load_norm_stats is features.load_norm_stats
    assert splits._validate_norm_stats is features._validate_norm_stats


def test_clip(raw):
    train, val = _train_val(raw)
    val = val.copy()
    val.iloc[0, val.columns.get_loc("feature_close")] = 1e3  # huge outlier
    unclipped = Normalizer().fit(train).transform(val)
    clipped = Normalizer(clip=5.0).fit(train).transform(val)
    cols = feature_columns("default")
    assert unclipped["feature_close"].abs().max() > 5
    assert clipped[cols].abs().to_numpy().max() <= 5.0
    np.testing.assert_array_equal(clipped[cols].to_numpy(), unclipped[cols].clip(-5, 5).to_numpy())
    assert clipped["feature_close"].iloc[0] == 5.0
    # clip=None is the default and clips nothing
    assert Normalizer().clip is None


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, "5"])
def test_bad_clip_raises(bad):
    with pytest.raises(ValueError, match="clip"):
        Normalizer(clip=bad)


def test_errors(raw, tmp_path):
    train, val = _train_val(raw)
    with pytest.raises(RuntimeError, match="not fitted"):
        Normalizer().transform(val)
    with pytest.raises(RuntimeError, match="not fitted"):
        Normalizer().stats
    with pytest.raises(RuntimeError, match="not fitted"):
        Normalizer().save(tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()
    norm = Normalizer().fit(train)
    with pytest.raises(ValueError, match="do not match"):
        norm.transform(val.drop(columns="feature_volume"))
    with pytest.raises(ValueError, match="do not match"):
        norm.transform(build_features(raw, "time"))
    with pytest.raises(ValueError, match="no feature_"):
        Normalizer().fit(train[["open", "close"]])
    with pytest.raises(ValueError):  # a single row has NaN std -> invalid stats
        Normalizer().fit(train.iloc[:1])
    with pytest.raises(ValueError):
        Normalizer.from_stats({"mean": {"feature_close": 0.0}, "std": {"feature_close": 0.0}})
    with pytest.raises(ValueError, match="same features"):
        Normalizer.from_stats({"mean": {"feature_close": 0.0}, "std": {"feature_open": 1.0}})
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"mean": {"feature_close": 0.0}, "std": {"feature_close": -1.0}}))
    with pytest.raises(ValueError):
        Normalizer.load(bad)
