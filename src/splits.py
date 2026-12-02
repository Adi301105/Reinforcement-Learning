"""Train / val / eval splits (issue #2; started as the issue #1 fallback stub, same signatures).

Every feature set in ``src.features.FEATURE_SETS`` is supported (``cfg["data"]["feature_set"]``,
default ``"default"``): features come from ``src.features.build_features`` and the column order
from ``src.features.feature_columns``. Warm-up: raw data is loaded from
``train_start - max(WARMUP, warmup_hours(feature_set))`` (WARMUP = 7 days, the stub's value), so
``default`` loads exactly the same range as the stub (same cache files, bit-identical values) and
a set with a longer warm-up (``technical``: 336 h) loads more history before ``train_start``.

The data layer (Binance download, validate_hourly, KNOWN_GAPS gap-fill, dated cache,
EVAL_START / EVAL_END / DATA_DIR) now lives in src/data.py; its names are re-exported here.
Only _load_raw reads this module's DATA_DIR / _download / KNOWN_GAPS (so monkeypatching them
here reaches it); the re-exported helpers themselves use src.data's names, so patch those in
src.data when calling a helper directly.

Clipping (optional ``cfg["data"]["clip"]``): absent or ``None`` = off (default, output unchanged).
Otherwise a finite number > 0 (bool rejected), only with ``normalize: true``: after the z-score,
every feature column of every returned split is clipped to [-clip, clip]. ``attrs["norm_stats"]``
(and so normalizer.json) stay the stats fitted on the unclipped train features; eval
(``envs.make_env(cfg, "eval")``) applies the same clip after its own z-score. An invalid clip
raises ValueError before any data is loaded (``check_clip``).

Hard rule: with ``include_eval=False`` nothing at or after ``val_end`` (which
must be <= EVAL_START) is downloaded, loaded or returned.
"""

from __future__ import annotations

import functools
import json
import math
import numbers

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
# normalizer.json helpers live in src/features.py (no circular import); re-exported here because
# train.py, envs.py, ensemble_eval.py and the tests import them from src.splits.
from src.features import _validate_norm_stats, load_norm_stats, save_norm_stats  # noqa: F401
from src import features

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
    """The notebook's causal features (kept for tests/test_features.py): build_features(df, "default")."""
    return features.build_features(df, "default")


def feature_names(cfg) -> list[str]:
    """Feature columns in observation order (the env appends 2 dynamic features after them).

    Unknown feature_set -> ValueError (from src.features).
    """
    return features.feature_columns(cfg["data"].get("feature_set", "default"))


def check_clip(data_cfg) -> float | None:
    """The validated ``data_cfg["clip"]``: None (absent or None = no clipping) or a float > 0.

    ValueError unless clip is a finite real number > 0 (bool rejected) and ``normalize`` is true
    (raw features have no fixed scale to clip to). Loads no data.
    """
    clip = data_cfg.get("clip")
    if clip is None:
        return None
    if isinstance(clip, bool) or not isinstance(clip, numbers.Real) or not math.isfinite(clip) or clip <= 0:
        raise ValueError(f"cfg.data.clip must be absent, null or a finite number > 0, got {clip!r}")
    if not data_cfg.get("normalize", False):
        raise ValueError("cfg.data.clip requires cfg.data.normalize: true (clipping applies to z-scored features)")
    return float(clip)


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
    feature_set = data.get("feature_set", "default")
    warmup = max(WARMUP, pd.Timedelta(hours=features.warmup_hours(feature_set)))

    ranges = {"train": (train_start, val_start), "val": (val_start, val_end)}
    if include_eval:
        ranges["eval"] = (EVAL_START, EVAL_END)
    load_start, load_end = train_start - warmup, (EVAL_END if include_eval else val_end)

    raw = _load_raw(load_start, load_end)
    filled = [pd.Timestamp(t) for t in raw.attrs.get("filled_hours", [])]
    if any(t >= val_start for t in filled):
        raise ValueError(f"filled known gap(s) {[t.isoformat() for t in filled]} are not all before "
                         f"val_start {val_start}: a filled candle may only touch training data")
    raw = raw.loc[(raw.index >= load_start) & (raw.index < load_end)]
    df = features.build_features(raw, feature_set)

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
    clip = check_clip(data)
    if clip is not None:  # after the z-score; stats stay those of the unclipped train features
        for part in splits.values():
            part[names] = part[names].clip(-clip, clip)
    return splits


def get_splits(cfg, include_eval: bool = False) -> dict[str, pd.DataFrame]:
    """{"train", "val"} (+ "eval" only if include_eval) with features built, normalised and validated.

    If cfg["data"]["normalize"], the train-fitted z-score stats are in df.attrs["norm_stats"].
    If cfg["data"]["clip"] is set, the z-scored features are clipped to [-clip, clip] (see module doc).
    """
    check_clip(cfg["data"])  # before any data is loaded
    data_key = json.dumps(cfg["data"], sort_keys=True, default=str)
    return {name: part.copy() for name, part in _build_splits(data_key, bool(include_eval)).items()}

