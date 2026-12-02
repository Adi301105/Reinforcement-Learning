"""Feature sets and the train-fitted normaliser (issue #2, Features and normalisation).

``build_features(df_raw, feature_set)`` adds causal columns named ``feature_*`` to validated hourly
OHLCV (``src.data.load_ohlcv``) and keeps every input column (open/high/low/close/volume,
date_close). Like the notebook, it then replaces +-inf by NaN and drops the NaN rows, so the
warm-up rows at the start go away.

Feature sets (each one is ONE experiment vs ``default``: default's 5 columns first, in the same
order, then one added group):

- ``default``      the notebook's 5 features (``feature_close, feature_open, feature_high,
                   feature_low, feature_volume``), same formulas as ``src.splits._default_features``.
- ``returns_vol``  + log returns over 4, 24 and 168 h; rolling std (ddof=1) of the hourly log
                   return over 24 and 168 h.
- ``technical``    + RSI(14) (Wilder: EWM alpha=1/14, adjust=False) scaled to [-1, 1] as
                   RSI/50 - 1; MACD histogram (EWM spans 12/26, signal 9, adjust=False) divided by
                   close; close/SMA(24) - 1; close/SMA(168) - 1.
- ``time``         + sin/cos of the hour of day and of the day of week, from the UTC index.

Causality: every column at row t uses only rows <= t (rolling windows, ``diff``/``shift`` with
positive lags, EWM with ``adjust=False``); no ``center=True``, back-fill or negative shift.
``tests/test_features.py`` checks that features on data truncated at t equal the full-data
features at t.

Warm-up (``warmup_hours``): the history a split needs before its first row.
- ``default`` / ``returns_vol`` / ``time``: 168 h (the notebook's 7 days). ``default`` needs 167
  rows strictly (rolling max over 168 h); ``returns_vol`` needs exactly 168 (168-h log return,
  168-h std of 1-h returns).
- ``technical``: 336 h. SMA(168) needs 167 rows to be non-NaN, but EWM values with adjust=False
  depend on their first row. 336 h is > 10x the slowest EWM span (26) and > 20x the RSI's
  1/alpha (14): the start's weight is (1 - 2/27)^336 ~ 6e-12 (MACD) and (13/14)^336 ~ 1.5e-11
  (RSI), so the features at a split's start no longer depend on how much history was loaded.

``Normalizer``: z-score fitted on the train split only (pandas mean/std, ddof=1; std == 0 -> 1.0,
as the stub), optional clipping to +-clip after scaling (default None = no clipping, bit-identical
to the stub). It reads/writes ``normalizer.json`` = ``{"mean": {feature: float}, "std": {feature:
float}}``, the format of ``save_norm_stats`` / ``load_norm_stats`` (defined here, re-exported by
``src.splits``).
"""

from __future__ import annotations

import json
import numbers
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]

DEFAULT_COLUMNS = ["feature_close", "feature_open", "feature_high", "feature_low", "feature_volume"]
_GROUP_COLUMNS = {
    "default": [],
    "returns_vol": ["feature_logret_4h", "feature_logret_24h", "feature_logret_168h",
                    "feature_vol_24h", "feature_vol_168h"],
    "technical": ["feature_rsi_14", "feature_macd_hist", "feature_close_sma_24", "feature_close_sma_168"],
    "time": ["feature_hour_sin", "feature_hour_cos", "feature_dow_sin", "feature_dow_cos"],
}
_WARMUP_HOURS = {"default": 168, "returns_vol": 168, "technical": 336, "time": 168}


# --- feature groups (each adds columns to a copy; no NaN handling here) ------------------------

def _default(df: pd.DataFrame) -> pd.DataFrame:
    """The notebook's causal features (same formulas and order as src.splits._default_features)."""
    df = df.copy()
    df["feature_close"] = df["close"].pct_change()
    df["feature_open"] = df["open"] / df["close"]
    df["feature_high"] = df["high"] / df["close"]
    df["feature_low"] = df["low"] / df["close"]
    df["feature_volume"] = df["volume"] / df["volume"].rolling(7 * 24).max()
    return df


def _returns_vol(df: pd.DataFrame) -> pd.DataFrame:
    df = _default(df)
    log_close = np.log(df["close"])
    for h in (4, 24, 168):
        df[f"feature_logret_{h}h"] = log_close.diff(h)
    hourly = log_close.diff()
    for w in (24, 168):
        df[f"feature_vol_{w}h"] = hourly.rolling(w).std()
    return df


def _technical(df: pd.DataFrame) -> pd.DataFrame:
    df = _default(df)
    close = df["close"]
    delta = close.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = (-delta).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    # RSI/50 - 1 = (gain - loss) / (gain + loss), in [-1, 1]; NaN (dropped) only on a fully flat history
    df["feature_rsi_14"] = (avg_gain - avg_loss) / (avg_gain + avg_loss)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    df["feature_macd_hist"] = (macd - signal) / close
    for w in (24, 168):
        df[f"feature_close_sma_{w}"] = close / close.rolling(w).mean() - 1
    return df


def _time(df: pd.DataFrame) -> pd.DataFrame:
    df = _default(df)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("feature_set 'time' needs a DatetimeIndex (date_open)")
    index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    hour = 2 * np.pi * index.hour.to_numpy() / 24
    dow = 2 * np.pi * index.dayofweek.to_numpy() / 7
    df["feature_hour_sin"] = np.sin(hour)
    df["feature_hour_cos"] = np.cos(hour)
    df["feature_dow_sin"] = np.sin(dow)
    df["feature_dow_cos"] = np.cos(dow)
    return df


FEATURE_SETS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "default": _default,
    "returns_vol": _returns_vol,
    "technical": _technical,
    "time": _time,
}


def _check_set(feature_set: str) -> None:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature_set {feature_set!r}; valid names: {sorted(FEATURE_SETS)}")


def feature_columns(feature_set: str) -> list[str]:
    """The feature_* columns of ``feature_set``, in observation order (default's 5 first)."""
    _check_set(feature_set)
    return DEFAULT_COLUMNS + _GROUP_COLUMNS[feature_set]


def warmup_hours(feature_set: str) -> int:
    """Hours of history needed before a split's start so that its first row is valid (see module doc)."""
    _check_set(feature_set)
    return _WARMUP_HOURS[feature_set]


def build_features(df_raw: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Add the causal feature_* columns of ``feature_set``; +-inf -> NaN, then drop NaN rows.

    Keeps every input column (open/high/low/close/volume and date_close); df_raw is not modified.
    """
    _check_set(feature_set)
    missing = [c for c in OHLCV if c not in df_raw.columns]
    if missing:
        raise ValueError(f"df_raw is missing the OHLCV column(s) {missing}")
    df = FEATURE_SETS[feature_set](df_raw)
    added = [c for c in df.columns if c.startswith("feature_") and c not in df_raw.columns]
    if added != feature_columns(feature_set):
        raise RuntimeError(f"feature_set {feature_set!r} built {added}, expected {feature_columns(feature_set)}")
    return df.replace([np.inf, -np.inf], np.nan).dropna()


# --- normaliser stats on disk (moved from src/splits.py, re-exported there) -------------------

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


# --- Normalizer --------------------------------------------------------------------------------

class Normalizer:
    """Z-score of the feature_* columns, with statistics fitted on the train split ONLY.

    ``Normalizer(clip=None)``: with ``clip`` (a positive number) the scaled values are clipped to
    [-clip, clip]. ``clip`` is not part of normalizer.json (the format is fixed to mean/std), so
    pass it again to ``load`` / ``from_stats``.
    """

    def __init__(self, clip: float | None = None):
        if clip is not None and (isinstance(clip, bool) or not isinstance(clip, numbers.Real)
                                 or not np.isfinite(clip) or clip <= 0):
            raise ValueError(f"clip must be None or a finite number > 0, got {clip!r}")
        self.clip = None if clip is None else float(clip)
        self._stats: dict | None = None

    # fitting / stats
    def fit(self, df_train: pd.DataFrame) -> "Normalizer":
        """Mean / std (ddof=1) of df_train's feature_* columns; std == 0 -> 1.0. Returns self."""
        names = [c for c in df_train.columns if c.startswith("feature_")]
        if not names:
            raise ValueError("fit: df_train has no feature_* columns")
        mean = df_train[names].mean()
        std = df_train[names].std().replace(0.0, 1.0)
        self._stats = _validate_norm_stats({"mean": mean.to_dict(), "std": std.to_dict()}, "fit")
        return self

    @property
    def stats(self) -> dict:
        """{"mean": {feature: float}, "std": {feature: float}} (a copy)."""
        self._require_fitted()
        return {key: dict(section) for key, section in self._stats.items()}

    @property
    def feature_names(self) -> list[str]:
        self._require_fitted()
        return list(self._stats["mean"])

    @classmethod
    def from_stats(cls, stats: dict, clip: float | None = None) -> "Normalizer":
        stats = _validate_norm_stats(stats, "from_stats")
        if set(stats["mean"]) != set(stats["std"]):
            raise ValueError("from_stats: 'mean' and 'std' must have the same features")
        norm = cls(clip=clip)
        norm._stats = stats
        return norm

    def _require_fitted(self) -> None:
        if self._stats is None:
            raise RuntimeError("Normalizer is not fitted: call fit(df_train), from_stats or load first")

    # applying
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Copy of df with the fitted feature_* columns z-scored (then clipped if clip is set)."""
        self._require_fitted()
        names = self.feature_names
        present = [c for c in df.columns if c.startswith("feature_")]
        if set(present) != set(names):
            raise ValueError(f"transform: feature columns {present} do not match the fitted features {names}")
        out = df.copy()
        scaled = (df[names] - pd.Series(self._stats["mean"])) / pd.Series(self._stats["std"])
        if self.clip is not None:
            scaled = scaled.clip(-self.clip, self.clip)
        out[names] = scaled
        return out

    # disk
    def save(self, path) -> None:
        """Write normalizer.json ({"mean": ..., "std": ...}, the save_norm_stats format)."""
        save_norm_stats(self.stats, path)

    @classmethod
    def load(cls, path, clip: float | None = None) -> "Normalizer":
        """Read a normalizer.json written by save / save_norm_stats."""
        return cls.from_stats(load_norm_stats(path), clip=clip)
