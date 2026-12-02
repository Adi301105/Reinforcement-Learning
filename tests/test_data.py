"""Tests for src/data.py (issue #2, Data): load_ohlcv, the dated cache and the known-gap rule.

Fully offline: src.data._download is monkeypatched with a synthetic valid hourly frame and the
cache lives in tmp_path.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src import data, splits
from src.data import EVAL_END, EVAL_START

START = pd.Timestamp("2026-05-01", tz="UTC")
END = pd.Timestamp("2026-05-08", tz="UTC")
COLUMNS = ["open", "high", "low", "close", "volume", "date_close"]


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def synthetic(start, end, seed=0):
    """Valid hourly OHLCV (+ date_close) with open time in [start, end), as _download returns it."""
    idx = pd.date_range(start, end, freq="h", inclusive="left", name="date_open")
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
def fake(monkeypatch):
    """Replaces src.data._download; state["drop"] = hours removed from the synthetic frame."""
    state = {"drop": [], "calls": []}

    def fake_download(start, end):
        state["calls"].append((start, end))
        df = synthetic(start, end)
        return df.drop(index=[t for t in state["drop"] if t in df.index])

    monkeypatch.setattr(data, "_download", fake_download)
    return state


def cache_files(path):
    return sorted(p.name for p in path.glob("*.pkl"))


# --- shape, cache --------------------------------------------------------------------------------

def test_index_columns_and_values(fake, tmp_path):
    df = data.load_ohlcv(START, END, cache_dir=tmp_path)
    assert df.index.name == "date_open"
    assert str(df.index.tz) == "UTC"
    assert list(df.columns) == COLUMNS
    assert len(df) == 7 * 24 and df.index[0] == START and df.index[-1] == END - pd.Timedelta(hours=1)
    assert df.attrs["filled_hours"] == []
    pd.testing.assert_frame_equal(df, synthetic(START, END), check_freq=False)


def test_cache_file_name_and_round_trip(fake, tmp_path, capsys):
    first = data.load_ohlcv(START, END, cache_dir=tmp_path)
    assert cache_files(tmp_path) == ["binance-BTCUSDT-1h-2026050100-2026050800.pkl"]
    assert len(fake["calls"]) == 1
    assert "Downloaded data: 168 candles" in capsys.readouterr().out

    second = data.load_ohlcv(START, END, cache_dir=tmp_path)
    assert len(fake["calls"]) == 1  # read from the cache, not downloaded again
    assert "Cached data: 168 candles" in capsys.readouterr().out
    pd.testing.assert_frame_equal(second, first)
    assert second.attrs["filled_hours"] == first.attrs["filled_hours"] == []


def test_default_cache_dir_is_data_dir(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA_DIR", tmp_path / "data")
    data.load_ohlcv(START, END)
    assert cache_files(tmp_path / "data") == ["binance-BTCUSDT-1h-2026050100-2026050800.pkl"]


@pytest.mark.parametrize("start, end", [
    ("2026-05-01", "2026-05-08"),                                          # str
    (dt.date(2026, 5, 1), dt.date(2026, 5, 8)),                            # datetime.date
    (pd.Timestamp("2026-05-01"), pd.Timestamp("2026-05-08")),              # naive Timestamp
    (pd.Timestamp("2026-05-01 02:00", tz="Europe/Paris"),                  # tz-aware, not UTC
     pd.Timestamp("2026-05-08 02:00", tz="Europe/Paris")),
])
def test_inputs_are_read_as_utc(fake, tmp_path, start, end):
    df = data.load_ohlcv(start, end, cache_dir=tmp_path)
    assert fake["calls"] == [(START, END)]
    assert str(fake["calls"][0][0].tz) == "UTC"
    assert cache_files(tmp_path) == ["binance-BTCUSDT-1h-2026050100-2026050800.pkl"]
    assert df.index[0] == START and str(df.index.tz) == "UTC"


# --- argument validation -------------------------------------------------------------------------

@pytest.mark.parametrize("start, end, match", [
    (END, START, "must be before"),
    (START, START, "must be before"),
    (ts("2026-05-01 00:30"), END, "start .* not exactly on the hour"),
    (START, ts("2026-05-08 00:00:01"), "end .* not exactly on the hour"),
    (ts("2026-09-01"), EVAL_END + pd.Timedelta(hours=1), "after EVAL_END"),
])
def test_invalid_arguments_raise_before_download(fake, tmp_path, start, end, match):
    with pytest.raises(ValueError, match=match):
        data.load_ohlcv(start, end, cache_dir=tmp_path)
    assert fake["calls"] == [] and cache_files(tmp_path) == []


def test_eval_window_and_long_history_allowed(fake, tmp_path):
    assert len(data.load_ohlcv(EVAL_START, EVAL_END, cache_dir=tmp_path)) == 31 * 24
    assert len(data.load_ohlcv("2019-01-01", "2019-01-02", cache_dir=tmp_path)) == 24


# --- known gaps ----------------------------------------------------------------------------------

REAL_GAP = ts("2023-03-24 13:00")
GAP_RANGE = (ts("2023-03-20"), ts("2023-03-28"))


def test_real_known_gap_is_the_2023_outage():
    assert data.KNOWN_GAPS == frozenset({REAL_GAP})
    assert splits.KNOWN_GAPS is data.KNOWN_GAPS


def test_known_gap_filled_with_flat_candle_and_recorded(fake, tmp_path, capsys):
    fake["drop"] = [REAL_GAP]
    df = data.load_ohlcv(*GAP_RANGE, cache_dir=tmp_path)
    ref = synthetic(*GAP_RANGE)
    prev_close = ref.loc[REAL_GAP - pd.Timedelta(hours=1), "close"]
    row = df.loc[REAL_GAP]
    assert row["open"] == row["high"] == row["low"] == row["close"] == prev_close
    assert row["volume"] == 0
    assert row["date_close"] == REAL_GAP + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    assert df.attrs["filled_hours"] == [REAL_GAP.isoformat()]
    assert f"filled known gap {REAL_GAP.isoformat()} with a flat candle" in capsys.readouterr().out
    others = df.drop(index=REAL_GAP)  # every other candle untouched
    pd.testing.assert_frame_equal(others, ref.loc[others.index], check_freq=False)

    # the filled frame is cached; the record survives the round trip
    again = data.load_ohlcv(*GAP_RANGE, cache_dir=tmp_path)
    assert len(fake["calls"]) == 1
    assert again.attrs["filled_hours"] == [REAL_GAP.isoformat()]
    assert f"filled known gap {REAL_GAP.isoformat()} (from cache)" in capsys.readouterr().out
    pd.testing.assert_frame_equal(again, df)

    # cache without attrs: recomputed from the flat zero-volume allow-listed row
    path = next(tmp_path.glob("*.pkl"))
    stripped = pd.read_pickle(path)
    stripped.attrs = {}
    stripped.to_pickle(path)
    assert data.load_ohlcv(*GAP_RANGE, cache_dir=tmp_path).attrs["filled_hours"] == [REAL_GAP.isoformat()]


def test_unknown_missing_hour_raises_and_is_not_cached(fake, tmp_path):
    fake["drop"] = [REAL_GAP + pd.Timedelta(hours=5)]
    with pytest.raises(ValueError, match="missing=1"):
        data.load_ohlcv(*GAP_RANGE, cache_dir=tmp_path)
    assert cache_files(tmp_path) == []


def test_known_plus_unknown_gap_fills_nothing_and_raises(fake, tmp_path):
    other = REAL_GAP + pd.Timedelta(hours=5)
    fake["drop"] = [REAL_GAP, other]
    with pytest.raises(ValueError, match=r"missing=2"):  # the known gap was NOT filled
        data.load_ohlcv(*GAP_RANGE, cache_dir=tmp_path)
    assert cache_files(tmp_path) == []
    raw = synthetic(*GAP_RANGE).drop(index=[REAL_GAP, other])
    out = data._fill_known_gaps(raw, *GAP_RANGE)
    assert len(out) == len(raw) and out.attrs["filled_hours"] == []


def test_known_gap_at_or_after_eval_start_never_filled(fake, tmp_path, monkeypatch):
    for gap in (EVAL_START, EVAL_START + pd.Timedelta(hours=3)):
        monkeypatch.setattr(data, "KNOWN_GAPS", frozenset({gap}))
        fake["drop"] = [gap]
        with pytest.raises(ValueError, match="eval period"):
            data.load_ohlcv(ts("2026-08-10"), EVAL_END, cache_dir=tmp_path)
    assert cache_files(tmp_path) == []


# --- the splits stub delegates to src.data -------------------------------------------------------

def test_splits_load_raw_delegates_to_load_ohlcv_with_splits_data_dir(tmp_path, monkeypatch):
    assert splits.load_ohlcv is data.load_ohlcv
    calls = []

    def spy(start, end, **kwargs):
        calls.append((start, end, kwargs))
        return "frame"

    monkeypatch.setattr(splits, "DATA_DIR", tmp_path / "stub-data")
    monkeypatch.setattr(splits, "load_ohlcv", spy)
    assert splits._load_raw(START, END) == "frame"
    assert calls == [(START, END, {"cache_dir": tmp_path / "stub-data", "download": splits._download,
                                   "known_gaps": splits.KNOWN_GAPS})]
