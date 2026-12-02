"""Train / val / eval splits -- FALLBACK STUB (issue #1, Setup).

Keeps the contract signatures so training can start before Ryan's data pipeline
is ready. It will be REPLACED by Ryan's implementation (issue #2) without
changing the signatures. Only the notebook's "default" feature set is supported.

Hard rule: with ``include_eval=False`` nothing at or after ``val_end`` (which
must be <= EVAL_START) is downloaded, loaded or returned.
"""

from __future__ import annotations

import functools
import json
import numbers
import ssl
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import certifi
import numpy as np
import pandas as pd

# Fixed evaluation window shared by all students; end is exclusive.
EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")
EVAL_END = pd.Timestamp("2026-09-17", tz="UTC")
WARMUP = pd.Timedelta(days=7)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Hours that Binance does not serve (exchange outage) and that may be filled with ONE flat candle
# each (open = high = low = close = previous close, volume = 0). Any other missing hour still makes
# validate_hourly raise. A known gap may only ever touch TRAINING data (checked in _build_splits).
KNOWN_GAPS = frozenset({
    pd.Timestamp("2023-03-24 13:00", tz="UTC"),  # Binance spot outage, 2023-03-24 (no 13:00 candle)
})

DEFAULT_FEATURES = ["feature_close", "feature_open", "feature_high", "feature_low", "feature_volume"]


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


def _fill_known_gaps(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Insert one flat candle per missing hour in [start, end) that is in KNOWN_GAPS.

    Flat candle: open = high = low = close = the previous candle's close, volume = 0,
    date_close = date_open + 1 h - 1 ms (Binance convention). Missing hours NOT in KNOWN_GAPS are
    left missing, so validate_hourly raises exactly as before. The filled hours are recorded in
    df.attrs["filled_hours"] (ISO strings, possibly empty).
    """
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    missing = expected.difference(df.index)
    to_fill = sorted(t for t in missing if t in KNOWN_GAPS)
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


def _recorded_filled_hours(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    """filled_hours of a cached frame: from attrs if present, else the flat zero-volume KNOWN_GAPS rows."""
    if "filled_hours" in df.attrs:
        return list(df.attrs["filled_hours"])
    out = []
    for t in sorted(KNOWN_GAPS):
        if start <= t < end and t in df.index:
            r = df.loc[t]
            if r["volume"] == 0 and r["open"] == r["high"] == r["low"] == r["close"]:
                out.append(t.isoformat())
    return out


def _load_raw(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Validated hourly OHLCV for [start, end), cached as data/binance-BTCUSDT-1h-<start>-<end>.pkl.

    Allow-listed missing hours (KNOWN_GAPS) are filled before validation (_fill_known_gaps) and the
    filled frame is cached; df.attrs["filled_hours"] lists them. Module-level so tests can
    monkeypatch it (offline).
    """
    path = DATA_DIR / f"binance-BTCUSDT-1h-{start:%Y%m%d%H}-{end:%Y%m%d%H}.pkl"
    if path.exists():
        df = pd.read_pickle(path)
        validate_hourly(df, start, end, "Cached data")
        df.attrs["filled_hours"] = _recorded_filled_hours(df, start, end)
        for t in df.attrs["filled_hours"]:
            print(f"filled known gap {t} (from cache)")
        return df
    df = _fill_known_gaps(_download(start, end), start, end)
    validate_hourly(df, start, end, "Downloaded data")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    return df


# --- features ------------------------------------------------------------------------------

def _default_features(df: pd.DataFrame) -> pd.DataFrame:
    """The notebook's causal features."""
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def feature_names(cfg) -> list[str]:
    """Feature columns in observation order (the env appends 2 dynamic features after them)."""
    feature_set = cfg["data"].get("feature_set", "default")
    if feature_set != "default":
        raise ValueError(f"stub splits only supports feature_set='default', got {feature_set!r}")
    return list(DEFAULT_FEATURES)


# --- splits --------------------------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def _build_splits(data_key: str, include_eval: bool) -> dict[str, pd.DataFrame]:
    data = json.loads(data_key)
    train_start, val_start, val_end = (_utc(data[k]) for k in ("train_start", "val_start", "val_end"))
    if val_end > EVAL_START:
        raise ValueError(f"val_end {val_end} is after EVAL_START {EVAL_START}")
    if train_start >= val_start:
        raise ValueError("train_start must be before val_start")
    if val_start >= val_end:
        raise ValueError("val_start must be before val_end")
    names = feature_names({"data": data})

    ranges = {"train": (train_start, val_start), "val": (val_start, val_end)}
    if include_eval:
        ranges["eval"] = (EVAL_START, EVAL_END)
    load_start, load_end = train_start - WARMUP, (EVAL_END if include_eval else val_end)

    raw = _load_raw(load_start, load_end)
    filled = [pd.Timestamp(t) for t in raw.attrs.get("filled_hours", [])]
    if any(t >= val_start for t in filled):
        raise ValueError(f"filled known gap(s) {[t.isoformat() for t in filled]} are not all before "
                         f"val_start {val_start}: a filled candle may only touch training data")
    raw = raw.loc[(raw.index >= load_start) & (raw.index < load_end)]
    df = _default_features(raw)

    splits = {}
    for name, (start, end) in ranges.items():
        part = df.loc[(df.index >= start) & (df.index < end)].copy()
        validate_hourly(part, start, end, name)
        part.attrs.pop("filled_hours", None)
        splits[name] = part
    # every filled hour is before val_start: train data or its warm-up (which feeds train features)
    splits["train"].attrs["filled_hours"] = [t.isoformat() for t in filled]
    assert splits["train"].index.max() < splits["val"].index.min(), "train/val overlap"
    assert splits["train"].index.max() < EVAL_START and splits["val"].index.max() < EVAL_START, \
        "train/val data reaches the eval period"
    if include_eval:
        assert splits["val"].index.max() < splits["eval"].index.min(), "val/eval overlap"

    if data.get("normalize", False):
        mean = splits["train"][names].mean()
        std = splits["train"][names].std().replace(0.0, 1.0)
        stats = {"mean": mean.to_dict(), "std": std.to_dict()}
        for part in splits.values():
            part[names] = (part[names] - mean) / std
            part.attrs["norm_stats"] = stats
    return splits


def get_splits(cfg, include_eval: bool = False) -> dict[str, pd.DataFrame]:
    """{"train", "val"} (+ "eval" only if include_eval) with features built, normalised and validated.

    If cfg["data"]["normalize"], the train-fitted z-score stats are in df.attrs["norm_stats"].
    """
    data_key = json.dumps(cfg["data"], sort_keys=True, default=str)
    return {name: part.copy() for name, part in _build_splits(data_key, bool(include_eval)).items()}


# --- normaliser stats on disk --------------------------------------------------------------

def _validate_norm_stats(stats, source) -> dict:
    """Check {"mean": {feature: number}, "std": {feature: number > 0}} and return it with plain floats.

    Shared by save_norm_stats and load_norm_stats so the two can never drift.
    Raises ValueError on a wrong structure, a non-finite / non-numeric value or std <= 0.
    """
    if not isinstance(stats, dict) or set(stats) != {"mean", "std"}:
        raise ValueError(f"{source}: expected an object with exactly the keys 'mean' and 'std'")
    out = {}
    for key in ("mean", "std"):
        section = stats[key]
        if not isinstance(section, dict) or not section:
            raise ValueError(f"{source}: {key!r} must be a non-empty object {{feature: number}}")
        values = {}
        for name, value in section.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real) or not np.isfinite(value):
                raise ValueError(f"{source}: {key}[{name!r}] = {value!r} is not a finite number")
            if key == "std" and value <= 0:
                raise ValueError(f"{source}: std[{name!r}] = {value!r} must be > 0")
            values[name] = float(value)
        out[key] = values
    return out


def save_norm_stats(stats: dict, path) -> None:
    """Write train-fitted z-score stats {"mean": {feature: float}, "std": {feature: float}} as JSON.

    Same structure as df.attrs["norm_stats"]; the training run saves it as normalizer.json.
    Validated first (same checks as load_norm_stats): invalid stats raise ValueError and
    nothing is written.
    """
    out = _validate_norm_stats(stats, f"stats for {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))


def load_norm_stats(path) -> dict:
    """Read and validate stats written by save_norm_stats."""
    return _validate_norm_stats(json.loads(Path(path).read_text()), path)
