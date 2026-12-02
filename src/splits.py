"""Train / val / eval splits -- FALLBACK STUB (issue #1, Setup).

Keeps the contract signatures so training can start before Ryan's data pipeline
is ready. It will be REPLACED by Ryan's implementation (issue #2) without
changing the signatures. Only the notebook's "default" feature set is supported.

The data layer (Binance download, validate_hourly, KNOWN_GAPS gap-fill, dated cache,
EVAL_START / EVAL_END / DATA_DIR) now lives in src/data.py; its names are re-exported here.
Only _load_raw reads this module's DATA_DIR / _download / KNOWN_GAPS (so monkeypatching them
here reaches it); the re-exported helpers themselves use src.data's names, so patch those in
src.data when calling a helper directly.

Hard rule: with ``include_eval=False`` nothing at or after ``val_end`` (which
must be <= EVAL_START) is downloaded, loaded or returned.
"""

from __future__ import annotations

import functools
import json
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (  # noqa: F401  (re-exported: tests and train.py use them through src.splits)
    DATA_DIR,
    EVAL_END,
    EVAL_START,
    KNOWN_GAPS,
    _download,
    _fill_known_gaps,
    _recorded_filled_hours,
    _utc,
    load_ohlcv,
    validate_hourly,
)

WARMUP = pd.Timedelta(days=7)

DEFAULT_FEATURES = ["feature_close", "feature_open", "feature_high", "feature_low", "feature_volume"]


def _load_raw(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Validated hourly OHLCV for [start, end): src.data.load_ohlcv with this module's DATA_DIR.

    Module-level so tests can monkeypatch it (offline). DATA_DIR, _download and KNOWN_GAPS are read
    from this module at call time, so monkeypatching them here still reaches load_ohlcv.
    """
    return load_ohlcv(start, end, cache_dir=DATA_DIR, download=_download, known_gaps=KNOWN_GAPS)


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
