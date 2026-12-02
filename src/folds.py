"""Walk-forward folds (W6 in results/hypotheses.md), expressed ONLY through the contract's existing
cfg["data"] keys train_start / val_start / val_end, so get_splits / make_env need no change.

Fold-set file (configs/folds/<name>.yaml):

    name: wf3
    folds:                       # val windows, UTC, start inclusive, end exclusive
      - {val_start: 2026-02-17, val_end: 2026-04-17}
      - ...

Rules (load_fold_set): at least one fold; val_start < val_end; windows contiguous and in
chronological order (each val_start == the previous val_end, hence non-overlapping); every
val_end <= EVAL_START (2026-08-17).

Fold k (1-based) of a config trains on the `data.train_years` CALENDAR years immediately before
its val window: train_start = val_start - train_years years (2026-02-17 -> 2025-02-17 for 1 year).
`data.train_years` is an optional config key (positive int, default 1) used ONLY here; plain runs
(no --folds) ignore it and keep the config's own train_start. derive_fold_config returns a copy of
the config with data.train_start / val_start / val_end replaced, `name` unchanged and two new
top-level keys `fold: k` and `fold_set: <name>`.

Data pre-build (the fallback stub downloads and caches every [train_start - 7 d, val_end) range
separately; do this once before a parallel sweep so the workers only read caches):

    .venv/bin/python -m src.folds --folds configs/folds/wf3.yaml --train-years 1 2

builds get_splits(cfg, include_eval=False) for every fold x train_years and prints candles,
first / last timestamps and the market (buy & hold, first -> last close) return of the train and
val windows. The eval split is never built.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
from pathlib import Path

import pandas as pd
import yaml

EVAL_START = pd.Timestamp("2026-08-17", tz="UTC")   # == src.splits.EVAL_START (checked in tests)
DEFAULT_TRAIN_YEARS = 1


def _utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(str(value)) if isinstance(value, dt.date) else pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def _as_cfg_date(ts: pd.Timestamp):
    """A UTC timestamp as it is written in configs: a plain date at midnight, else an ISO string."""
    ts = ts.tz_convert("UTC")
    return ts.date() if ts == ts.normalize() else ts.isoformat()


def load_fold_set(path) -> dict:
    """{"name": str, "folds": [(val_start, val_end), ...]} (UTC Timestamps); ValueError if invalid."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or not raw.get("name") or not isinstance(raw.get("folds"), list):
        raise ValueError(f"{path}: expected `name:` and a `folds:` list of {{val_start, val_end}}")
    windows = []
    for i, f in enumerate(raw["folds"], 1):
        if not isinstance(f, dict) or set(f) != {"val_start", "val_end"}:
            raise ValueError(f"{path}: fold {i} must have exactly val_start and val_end, got {f!r}")
        windows.append((_utc(f["val_start"]), _utc(f["val_end"])))
    validate_windows(windows, str(path))
    return {"name": str(raw["name"]), "folds": windows}


def validate_windows(windows, label: str = "folds") -> None:
    if not windows:
        raise ValueError(f"{label}: no folds")
    for i, (start, end) in enumerate(windows, 1):
        if not start < end:
            raise ValueError(f"{label}: fold {i} val_start {start} is not before val_end {end}")
        if end > EVAL_START:
            raise ValueError(f"{label}: fold {i} val_end {end} is after EVAL_START {EVAL_START}")
        if i > 1 and start != windows[i - 2][1]:
            raise ValueError(f"{label}: fold {i} val_start {start} != fold {i - 1} val_end "
                             f"{windows[i - 2][1]} (windows must be contiguous and in order)")


def train_years_of(cfg: dict) -> int:
    years = cfg.get("data", {}).get("train_years", DEFAULT_TRAIN_YEARS)
    if isinstance(years, bool) or not isinstance(years, int) or years <= 0:
        raise ValueError(f"data.train_years must be a positive int, got {years!r}")
    return years


def fold_dates(val_start: pd.Timestamp, val_end: pd.Timestamp, train_years: int) -> dict:
    """{"train_start", "val_start", "val_end"} (UTC Timestamps) of one fold."""
    if isinstance(train_years, bool) or not isinstance(train_years, int) or train_years <= 0:
        raise ValueError(f"train_years must be a positive int, got {train_years!r}")
    return {"train_start": val_start - pd.DateOffset(years=train_years), "val_start": val_start,
            "val_end": val_end}


def derive_fold_config(cfg: dict, fold_set: dict, k: int) -> dict:
    """Copy of cfg for fold k (1-based): data dates replaced, + top-level fold / fold_set."""
    if not 1 <= k <= len(fold_set["folds"]):
        raise ValueError(f"fold {k} not in 1..{len(fold_set['folds'])}")
    dates = fold_dates(*fold_set["folds"][k - 1], train_years_of(cfg))
    out = copy.deepcopy(cfg)
    out["data"].update({key: _as_cfg_date(v) for key, v in dates.items()})
    out["fold"], out["fold_set"] = int(k), fold_set["name"]
    return out


# --- data pre-build ------------------------------------------------------------------------

def _window_info(df: pd.DataFrame) -> dict:
    close = df["close"].to_numpy(dtype=float)
    return {"candles": len(df), "first": df.index.min(), "last": df.index.max(),
            "market_return": float(close[-1] / close[0] - 1)}


def prebuild(fold_set: dict, train_years_list, base_cfg: dict) -> list[dict]:
    """get_splits(include_eval=False) for every fold x train_years; one info row per fold range."""
    from src.splits import EVAL_START as SPLITS_EVAL_START, get_splits  # needs the data stack
    assert SPLITS_EVAL_START == EVAL_START
    rows = []
    for years in train_years_list:
        for k in range(1, len(fold_set["folds"]) + 1):
            cfg = derive_fold_config({**base_cfg, "data": {**base_cfg["data"], "train_years": int(years)}},
                                     fold_set, k)
            parts = get_splits(cfg, include_eval=False)
            assert set(parts) == {"train", "val"}
            tr, va = _window_info(parts["train"]), _window_info(parts["val"])
            limit = EVAL_START
            assert tr["last"] < _utc(cfg["data"]["val_start"]) <= va["first"]
            assert va["last"] < _utc(cfg["data"]["val_end"]) <= limit
            rows.append({"train_years": int(years), "fold": k, "train_start": str(cfg["data"]["train_start"]),
                         "val_start": str(cfg["data"]["val_start"]), "val_end": str(cfg["data"]["val_end"]),
                         "train_candles": tr["candles"], "train_first": tr["first"], "train_last": tr["last"],
                         "val_candles": va["candles"], "val_first": va["first"], "val_last": va["last"],
                         "max_before_eval": bool(va["last"] < limit),
                         "train_market_return": tr["market_return"], "val_market_return": va["market_return"]})
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Pre-build (download + cache) the data of every walk-forward fold.")
    p.add_argument("--folds", required=True, help="configs/folds/<name>.yaml")
    p.add_argument("--train-years", type=int, nargs="+", default=[DEFAULT_TRAIN_YEARS])
    p.add_argument("--config", default="configs/dqn_dueling.yaml", help="data / feature settings to use")
    args = p.parse_args(argv)
    fold_set = load_fold_set(args.folds)
    base = yaml.safe_load(Path(args.config).read_text())
    rows = prebuild(fold_set, args.train_years, base)
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
