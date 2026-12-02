"""Tests for scripts/data_figures.py (issue #2, notebook 01_data).

Offline: `splits._load_raw` is monkeypatched with synthetic valid hourly OHLCV (as in
tests/test_splits.py), and every requested range is checked to end before the eval period.
Plus a static guard: the script never asks for the eval split and its dates end <= 2026-08-17.
"""
import ast
import inspect
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import data_figures as dfig
from src import splits
from src.splits import EVAL_START

REPO = Path(__file__).resolve().parents[1]
GRID_START = pd.Timestamp("2024-08-01", tz="UTC")


def synthetic_ohlcv(end=EVAL_START, seed=0):
    idx = pd.date_range(GRID_START, end, freq="h", inclusive="left", name="date_open")
    rng = np.random.default_rng(seed)
    n = len(idx)
    close = 60_000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.003, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.003, n))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": rng.uniform(10, 1000, n)}, index=idx)
    df["date_close"] = df.index + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
    return df


@pytest.fixture
def fake_data(monkeypatch):
    monkeypatch.chdir(REPO)
    frame = synthetic_ohlcv()
    calls = []

    def fake_load_raw(start, end):
        calls.append((start, end))
        assert end <= EVAL_START, f"requested data up to {end}, past EVAL_START"
        return frame.loc[(frame.index >= start) & (frame.index < end)].copy()

    dfig.clear_cache()
    monkeypatch.setattr(splits, "_load_raw", fake_load_raw)
    yield calls
    dfig.clear_cache()


def test_every_figure_is_written(fake_data, tmp_path):
    res = dfig.make_all(tmp_path)
    assert set(res) == {f.__name__ for f in dfig.FIGS}
    for name, (path, table) in res.items():
        assert path.parent == tmp_path and path.name.startswith("01_"), name
        assert path.suffix == ".png" and path.stat().st_size > 10_000, name
        assert len(table) > 0, name
    assert fake_data and all(end <= EVAL_START for _, end in fake_data)


def test_tables_are_consistent(fake_data, tmp_path):
    _, regimes = dfig.fig_price_regimes(tmp_path)
    assert list(regimes["period"][:2]) == ["default train", "default val"]
    assert (pd.to_datetime(regimes["end (excl.)"]) <= EVAL_START.tz_localize(None)).all()
    # default train market return = last close / first close - 1 of the train split (src.metrics)
    train = splits.get_splits({"data": {**dfig.base_data_cfg(), "normalize": False}})["train"]
    assert regimes["market_return_%"].iloc[0] == pytest.approx(
        100 * (train["close"].iloc[-1] / train["close"].iloc[0] - 1))
    _, drift = dfig.fig_feature_drift(tmp_path)
    assert drift["feature"].is_unique and len(drift) == 18  # union of the 4 sets, dedup


def _tree():
    return ast.parse(inspect.getsource(dfig))


def test_static_guard_no_eval():
    src = inspect.getsource(dfig)
    assert "include_eval" not in src
    assert "make_env" not in src and "run_eval" not in src
    strings = [n.value for n in ast.walk(_tree()) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert "eval" not in strings
    # every date written in the script ends at or before the start of the eval period
    dates = [pd.Timestamp(d) for s in strings for d in re.findall(r"\d{4}-\d{2}-\d{2}", s)]
    assert dates and max(dates) <= pd.Timestamp("2026-08-17")
    assert dfig.SPAN_END <= EVAL_START and dfig.LOAD_START < dfig.SPAN_START


def test_pre_eval_assert_rejects_eval_rows():
    frame = synthetic_ohlcv(end=EVAL_START + pd.Timedelta(hours=1))
    with pytest.raises(AssertionError):
        dfig._pre_eval(frame, "test")
