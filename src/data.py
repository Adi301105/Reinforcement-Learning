"""Data layer (issue #2): validated hourly BTC/USDT OHLCV from Binance, with a dated cache.

``load_ohlcv(start, end)`` returns the candles whose open time is in ``[start, end)``:

- columns ``open, high, low, close, volume, date_close``; index ``date_open`` (UTC, tz-aware);
- checked by ``validate_hourly`` (verbatim from the notebook): every hour present, no extra or
  duplicate hour, finite and consistent OHLCV values;
- cached as ``data/binance-BTCUSDT-1h-<start:%Y%m%d%H>-<end:%Y%m%d%H>.pkl``; a second call with the
  same range reads the cache and does not download again.

Any start works (a longer training history only needs an earlier ``start``). The arguments are
checked before anything is downloaded: ``start < end``, both exactly on the hour, and
``end <= EVAL_END``.

Known gaps: Binance does not serve some hours (exchange outages). Only the hours in ``KNOWN_GAPS``
are filled, each with one flat candle (open = high = low = close = previous close, volume 0,
``date_close`` = ``date_open`` + 1 h - 1 ms). If any missing hour is not on the list, nothing is
filled and ``validate_hourly`` raises. A known gap at or after ``EVAL_START`` is never filled. The
filled hours are recorded in ``df.attrs["filled_hours"]`` (ISO strings, ``[]`` if none) and the
filled frame is what gets cached.

The splits (``src/splits.py``) decide which range is loaded; nothing here knows about train / val.
"""

from __future__ import annotations

import json
import ssl
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlencode
from urllib.request import urlopen

import certifi
import numpy as np
import pandas as pd

# Fixed evaluation window shared by all students; end is exclusive.
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Hours that Binance does not serve (exchange outage) and that may be filled with ONE flat candle
# each (open = high = low = close = previous close, volume = 0). Any other missing hour still makes
# validate_hourly raise. A known gap may only ever touch TRAINING data (checked in src/splits.py).
KNOWN_GAPS = frozenset({
    pd.Timestamp("2023-03-24 13:00", tz="UTC"),  # Binance spot outage, 2023-03-24 (no 13:00 candle)
})


def _utc(value) -> pd.Timestamp:
    """datetime.date / str / Timestamp -> tz-aware UTC Timestamp."""
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


# --- notebook port: validation and Binance download ------------------------------------------

def validate_hourly(frame, start, end, label):
    """Verbatim from the notebook."""
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(frame.index)
    unexpected = frame.index.difference(expected)
    if (frame.empty or frame.index.has_duplicates or not frame.index.is_monotonic_increasing
            or len(missing) or len(unexpected)):
        raise ValueError(f"{label}: incomplete/invalid hourly data; "
                         f"missing={len(missing)}, unexpected={len(unexpected)}, "
                         f"first missing={missing[:5].tolist()}")
    values = frame[["open", "high", "low", "close", "volume"]]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"{label}: non-finite OHLCV values")
    if ((values[["open", "high", "low", "close"]] <= 0).any().any()
            or (values["volume"] < 0).any()
            or (values["high"] < values[["open", "low", "close"]].max(axis=1)).any()
            or (values["low"] > values[["open", "high", "close"]].min(axis=1)).any()):
        raise ValueError(f"{label}: invalid OHLCV values")
    print(f"{label}: {len(frame):,} candles, {frame.index.min()} to {frame.index.max()}; no missing hours")


def _download(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly BTCUSDT klines with open time in [start, end), as in the notebook."""
    rows = []
    cursor = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    while cursor < end_ms:
        query = urlencode(dict(symbol="BTCUSDT", interval="1h", startTime=cursor,
                               endTime=end_ms - 1, limit=1000))
        with urlopen("https://data-api.binance.vision/api/v3/klines?" + query, timeout=30,
                     context=ssl.create_default_context(cafile=certifi.where())) as response:
            batch = json.load(response)
        if not isinstance(batch, list) or not batch:
            raise RuntimeError(f"Binance returned no usable data at {cursor}: {batch}")
        next_cursor = int(batch[-1][0]) + 3_600_000
        if next_cursor <= cursor:
            raise RuntimeError("Binance pagination did not advance")
        rows.extend(batch)
        cursor = next_cursor
        time.sleep(0.1)
    df = pd.DataFrame([row[1:6] for row in rows],
                      columns=["open", "high", "low", "close", "volume"], dtype=float,
                      index=pd.to_datetime([row[0] for row in rows], unit="ms", utc=True))
    df.index.name = "date_open"
    df["date_close"] = pd.to_datetime([row[6] for row in rows], unit="ms", utc=True)
    return df


# --- known gaps --------------------------------------------------------------------------------

def _fill_known_gaps(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                     known_gaps: frozenset | None = None) -> pd.DataFrame:
    """Insert one flat candle per missing hour in [start, end) that is in known_gaps (default KNOWN_GAPS).

    Flat candle: open = high = low = close = the previous candle's close, volume = 0,
    date_close = date_open + 1 h - 1 ms (Binance convention). Missing hours NOT in the allow-list are
    left missing, so validate_hourly raises exactly as before. The filled hours are recorded in
    df.attrs["filled_hours"] (ISO strings, possibly empty).
    """
    known_gaps = KNOWN_GAPS if known_gaps is None else known_gaps
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(df.index)
    to_fill = sorted(t for t in missing if t in known_gaps)
    if any(t >= EVAL_START for t in to_fill):
        raise ValueError(f"known gap(s) {to_fill} reach the eval period (>= {EVAL_START}); never filled")
    if len(missing) > len(to_fill):  # unknown gaps: no filling at all, validate_hourly raises
        df.attrs["filled_hours"] = []
        return df
    filled = df
    for t in to_fill:
        prev = filled.loc[filled.index < t]
        if prev.empty:
            raise ValueError(f"known gap {t} has no previous candle to copy the close from")
        close = float(prev["close"].iloc[-1])
        row = pd.DataFrame({"open": close, "high": close, "low": close, "close": close, "volume": 0.0},
                           index=pd.DatetimeIndex([t], name=df.index.name))
        if "date_close" in df.columns:
            row["date_close"] = t + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)
        filled = pd.concat([filled, row[df.columns]]).sort_index()
        print(f"filled known gap {t.isoformat()} with a flat candle (close {close}, volume 0)")
    filled.attrs["filled_hours"] = [t.isoformat() for t in to_fill]
    return filled


def _recorded_filled_hours(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                           known_gaps: frozenset | None = None) -> list[str]:
    """filled_hours of a cached frame: from attrs if present, else the flat zero-volume known-gap rows."""
    if "filled_hours" in df.attrs:
        return list(df.attrs["filled_hours"])
    known_gaps = KNOWN_GAPS if known_gaps is None else known_gaps
    out = []
    for t in sorted(known_gaps):
        if start <= t < end and t in df.index:
            r = df.loc[t]
            if r["volume"] == 0 and r["open"] == r["high"] == r["low"] == r["close"]:
                out.append(t.isoformat())
    return out


# --- public entry point ------------------------------------------------------------------------

def _check_range(start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Raise ValueError unless start < end, both on the hour, and end <= EVAL_END."""
    for name, ts in (("start", start), ("end", end)):
        if ts != ts.floor("h"):
            raise ValueError(f"{name} {ts} is not exactly on the hour")
    if start >= end:
        raise ValueError(f"start {start} must be before end {end}")
    if end > EVAL_END:
        raise ValueError(f"end {end} is after EVAL_END {EVAL_END}: there is no data to load past it")


def load_ohlcv(start, end, *, cache_dir=None,
               download: Callable[[pd.Timestamp, pd.Timestamp], pd.DataFrame] | None = None,
               known_gaps: frozenset | None = None) -> pd.DataFrame:
    """Validated hourly OHLCV (+ date_close) with open time in [start, end); index "date_open", UTC.

    start / end: str, datetime.date or Timestamp; naive values are read as UTC. Cached as
    <cache_dir>/binance-BTCUSDT-1h-<start:%Y%m%d%H>-<end:%Y%m%d%H>.pkl (cache_dir defaults to
    DATA_DIR). Allow-listed missing hours (known_gaps, default KNOWN_GAPS) are filled before
    validation (_fill_known_gaps) and the filled frame is cached; df.attrs["filled_hours"] lists them.
    download (default _download) fetches the raw klines on a cache miss; injectable for offline tests.

    Raises ValueError on invalid arguments (see _check_range) and on invalid / incomplete data.
    """
    start, end = _utc(start), _utc(end)
    _check_range(start, end)
    cache_dir = Path(DATA_DIR if cache_dir is None else cache_dir)
    download = _download if download is None else download
    path = cache_dir / f"binance-BTCUSDT-1h-{start:%Y%m%d%H}-{end:%Y%m%d%H}.pkl"
    if path.exists():
        df = pd.read_pickle(path)
        validate_hourly(df, start, end, "Cached data")
        df.attrs["filled_hours"] = _recorded_filled_hours(df, start, end, known_gaps)
        for t in df.attrs["filled_hours"]:
            print(f"filled known gap {t} (from cache)")
        return df
    df = _fill_known_gaps(download(start, end), start, end, known_gaps)
    validate_hourly(df, start, end, "Downloaded data")
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    return df
