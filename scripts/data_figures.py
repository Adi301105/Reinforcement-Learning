"""Data-exploration figures and tables of analysis/01_data.ipynb (issue #2, nice-to-have).

    .venv/bin/python -m scripts.data_figures [--out reports/figures]

Run from the repo root. Unlike scripts/make_figures.py (committed results only, never imports src),
this script loads market data, always through ``src.splits``: ``splits._load_raw`` for the price
span and ``splits.get_splits`` (train/val only) for the features. Data come from the dated cache in
data/ or Binance's public API.

Hard rule: the eval period (from EVAL_START = 2026-08-17 on) is never loaded or shown. Every
date below ends at or before 2026-08-17 (exclusive end), the splits are requested without the
eval split, and ``_pre_eval`` asserts on every loaded frame that its last candle opens before EVAL_START.

Each ``fig_*`` function writes one PNG ``01_*.png`` into ``out`` and returns (path, table), the
table being the DataFrame of the numbers drawn. Colours follow make_figures (same rcParams):
blue = train, orange = val, grey = the wf3 val windows.
"""
from __future__ import annotations

import argparse
import functools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from scripts import make_figures as mf  # noqa: E402  (palette + rcParams; mf imports no src)
from src import splits  # noqa: E402
from src.features import FEATURE_SETS, feature_columns  # noqa: E402

DEFAULT_OUT = Path("reports/figures")
BASE_CONFIG = Path("configs/dqn_baseline.yaml")
FOLDS_CONFIG = Path("configs/folds/wf3.yaml")

# Price span shown: two years up to the start of the eval period (end exclusive).
SPAN_START = pd.Timestamp("2024-08-17", tz="UTC")
SPAN_END = pd.Timestamp("2026-08-17", tz="UTC")
# One extra week loaded before SPAN_START so the 168 h rolling volatility exists from SPAN_START.
LOAD_START = pd.Timestamp("2024-08-10", tz="UTC")
ROLL = 168
HOURS_PER_YEAR = 24 * 365
OUTLIER_Z = 5.0  # W10: data.clip 5

C_TRAIN = mf.C_BASE   # blue
C_VAL = mf.C_CAND     # orange
C_WF = mf.C_OTHER     # grey
C_NORMAL = mf.C_FLAT  # dark grey dashed reference
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#1f5fae", "#efefef", "#ec4647"])

assert SPAN_END <= splits.EVAL_START and LOAD_START < SPAN_START


# ----------------------------------------------------------------------------- loading
def _pre_eval(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Return df after asserting that no candle reaches the eval period."""
    assert len(df) and df.index.max() < splits.EVAL_START, f"{label} reaches the eval period"
    return df


def _ts(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


@functools.lru_cache(maxsize=1)
def base_data_cfg() -> dict:
    """data section of configs/dqn_baseline.yaml (default split and normalisation), checked pre-eval."""
    data = yaml.safe_load(BASE_CONFIG.read_text())["data"]
    assert _ts(data["val_end"]) <= splits.EVAL_START
    return data


def periods() -> pd.DataFrame:
    """Default train / val and the wf3 val windows: name, kind, start, end (UTC, end exclusive)."""
    d = base_data_cfg()
    rows = [("default train", "train", d["train_start"], d["val_start"]),
            ("default val", "val", d["val_start"], d["val_end"])]
    folds = yaml.safe_load(FOLDS_CONFIG.read_text())["folds"]
    rows += [(f"wf3 fold {k} val", "wf3", f["val_start"], f["val_end"]) for k, f in enumerate(folds, 1)]
    p = pd.DataFrame(rows, columns=["period", "kind", "start", "end"])
    p["start"], p["end"] = p["start"].map(_ts), p["end"].map(_ts)
    assert (p["end"] <= splits.EVAL_START).all() and (p["start"] >= SPAN_START).all()
    return p


@functools.lru_cache(maxsize=1)
def price_span() -> pd.DataFrame:
    """Validated hourly OHLCV for [LOAD_START, SPAN_END) plus logret (hourly log return of close)."""
    raw = _pre_eval(splits._load_raw(LOAD_START, SPAN_END), "price span")
    df = raw[["open", "high", "low", "close", "volume"]].copy()
    df["logret"] = np.log(df["close"]).diff()
    return df


def _slice(df: pd.DataFrame, start, end) -> pd.DataFrame:
    return df.loc[(df.index >= start) & (df.index < end)]


@functools.lru_cache(maxsize=8)
def _set_splits(feature_set: str, normalize: bool) -> dict[str, pd.DataFrame]:
    cfg = {"data": {**base_data_cfg(), "feature_set": feature_set, "normalize": normalize}}
    cfg["data"].pop("clip", None)  # drift is measured on the unclipped z-scores
    out = splits.get_splits(cfg)
    assert set(out) == {"train", "val"}
    return {k: _pre_eval(v, f"{feature_set} {k}") for k, v in out.items()}


def all_features(normalize: bool) -> dict[str, pd.DataFrame]:
    """{"train", "val"}: the union of every feature set's columns (dedup), default split.

    Each set is built by get_splits with the default config (normalize as given, no clip); the
    default 5 columns are identical in every set (same formulas, same train rows), so they are
    taken from the first set only. Rows: the split's hours (identical across sets).
    """
    out = {}
    for split in ("train", "val"):
        parts, seen = [], set()
        for s in FEATURE_SETS:
            cols = [c for c in feature_columns(s) if c not in seen]
            seen.update(cols)
            parts.append(_set_splits(s, normalize)[split][cols])
        frame = pd.concat(parts, axis=1, join="inner")
        assert len(frame) == len(parts[0])
        out[split] = frame
    return out


def clear_cache() -> None:
    """Forget loaded data (tests swap splits._load_raw between calls)."""
    for f in (base_data_cfg, price_span, _set_splits):
        f.cache_clear()
    splits._build_splits.cache_clear()


def _short(col: str) -> str:
    return col.removeprefix("feature_")


def _shade(ax, p: pd.DataFrame, label: bool = True):
    """Shade default train / val; mark the wf3 val windows with grey bars along the top."""
    for _, r in p.iterrows():
        if r.kind == "train":
            ax.axvspan(r.start, r.end, color=C_TRAIN, alpha=0.08, lw=0, label="default train" if label else None)
        elif r.kind == "val":
            ax.axvspan(r.start, r.end, color=C_VAL, alpha=0.15, lw=0, label="default val" if label else None)
    wf = p[p.kind == "wf3"]
    for i, (_, r) in enumerate(wf.iterrows()):
        ax.axvline(r.start, color=C_WF, lw=0.8, ls="--")
        ax.annotate(f"wf3 {i + 1}", xy=(r.start + (r.end - r.start) / 2, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=mf.C_TEXT)
    if len(wf):
        ax.axvline(wf.end.max(), color=C_WF, lw=0.8, ls="--", label="wf3 val windows" if label else None)


# ----------------------------------------------------------------------------- figures
def fig_price_regimes(out: Path = DEFAULT_OUT):
    """BTC close (log scale) over the span; table: market return, annualised vol, max drawdown per period."""
    df = _slice(price_span(), SPAN_START, SPAN_END)
    p = periods()
    rows = []
    for _, r in p.iterrows():
        s = _slice(df, r.start, r.end)
        c = s["close"]
        lr = np.log(c).diff().dropna()  # within the period only, as the env's market return
        rows.append({"period": r.period, "start": r.start.date(), "end (excl.)": r.end.date(), "hours": len(s),
                     "market_return_%": 100 * (c.iloc[-1] / c.iloc[0] - 1),
                     "ann_vol_%": 100 * lr.std() * np.sqrt(HOURS_PER_YEAR),
                     "max_drawdown_%": 100 * float((c / c.cummax() - 1).min())})
    table = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(13, 5))
    _shade(ax, p)
    ax.plot(df.index, df["close"], color=mf.C_TEXT, lw=1.0, label="BTC/USDT close (hourly)")
    ax.set_yscale("log")
    ticks = [v for v in (40_000, 50_000, 60_000, 70_000, 80_000, 100_000, 120_000, 150_000)
             if df["close"].min() * 0.9 <= v <= df["close"].max() * 1.1]
    if ticks:
        ax.set_yticks(ticks, [f"{v / 1e3:.0f}k" for v in ticks])
    ax.minorticks_off()
    ax.set(title=f"BTC/USDT {SPAN_START:%Y-%m-%d} → {SPAN_END:%Y-%m-%d} (eval period not shown)",
           xlabel="date (UTC)", ylabel="close (USDT, log scale)")
    ax.legend(loc="upper left", ncol=4)
    fig.autofmt_xdate()
    fig.tight_layout()
    return mf._save(fig, out, "01_price_regimes"), table


def _period_returns(kind: str) -> pd.Series:
    r = periods().set_index("kind").loc[kind]
    return _slice(price_span(), r.start, r.end)["logret"]


def fig_return_distribution(out: Path = DEFAULT_OUT):
    """Hourly log returns on default train vs val: density (log y) with a normal fit per split."""
    rets = {"train": _period_returns("train"), "val": _period_returns("val")}
    rows = []
    for name, r in rets.items():
        r = r.dropna()
        sd = r.std()
        rows.append({"split": name, "hours": len(r), "mean_bp": 1e4 * r.mean(), "std_%": 100 * sd,
                     "skew": r.skew(), "excess_kurtosis": r.kurt(),
                     "share_abs_gt_3sd_%": 100 * float((np.abs(r - r.mean()) > 3 * sd).mean()),
                     "min_%": 100 * r.min(), "max_%": 100 * r.max()})
    table = pd.DataFrame(rows)
    table.attrs["normal_share_abs_gt_3sd_%"] = 0.27  # 2 * (1 - Phi(3)) for a normal distribution

    allr = pd.concat(rets.values()).dropna()
    lim = float(np.abs(allr).max()) * 1.02
    bins = np.linspace(-lim, lim, 121)
    x = np.linspace(-lim, lim, 600)
    fig, ax = plt.subplots(figsize=(11, 5))
    for (name, r), color in zip(rets.items(), (C_TRAIN, C_VAL)):
        r = r.dropna()
        ax.hist(100 * r, bins=100 * bins, density=True, histtype="step", lw=2, color=color,
                label=f"{name} ({len(r):,} h)")
        mu, sd = 100 * r.mean(), 100 * r.std()
        ax.plot(100 * x, np.exp(-0.5 * ((100 * x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
                color=color, lw=1.2, ls="--", label=f"normal fit ({name})")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 5)
    ax.set(title="Hourly log returns: default train vs val (log density)",
           xlabel="hourly log return (%)", ylabel="density (log scale)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return mf._save(fig, out, "01_return_distribution"), table


def fig_rolling_vol(out: Path = DEFAULT_OUT):
    """168 h rolling std of hourly log returns, annualised (%), over the span; table per period."""
    df = price_span()
    vol = (100 * df["logret"].rolling(ROLL).std() * np.sqrt(HOURS_PER_YEAR))
    vol = vol.loc[(vol.index >= SPAN_START) & (vol.index < SPAN_END)]
    assert vol.notna().all()
    p = periods()
    table = pd.DataFrame([{"period": r.period, "median_%": _slice(vol, r.start, r.end).median(),
                           "min_%": _slice(vol, r.start, r.end).min(), "max_%": _slice(vol, r.start, r.end).max()}
                          for _, r in p.iterrows()])
    fig, ax = plt.subplots(figsize=(13, 4.5))
    _shade(ax, p)
    ax.plot(vol.index, vol, color=mf.C_TEXT, lw=1.0, label=f"{ROLL} h rolling volatility")
    ax.set_ylim(bottom=0)
    ax.set(title=f"Rolling {ROLL} h volatility of hourly log returns (annualised)",
           xlabel="date (UTC)", ylabel="annualised volatility (%)")
    ax.legend(loc="upper left", ncol=4)
    fig.autofmt_xdate()
    fig.tight_layout()
    return mf._save(fig, out, "01_rolling_vol"), table


def fig_seasonality(out: Path = DEFAULT_OUT):
    """Mean and std of hourly log returns by hour of day (UTC) and by weekday, default train only."""
    r = _period_returns("train").dropna()
    frames = []
    for key, labels in (("hour", list(range(24))), ("weekday", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])):
        g = r.groupby(r.index.hour if key == "hour" else r.index.dayofweek)
        t = pd.DataFrame({"by": key, "bucket": [labels[i] for i in g.mean().index], "n": g.size().to_numpy(),
                          "mean_bp": 1e4 * g.mean().to_numpy(), "std_%": 100 * g.std().to_numpy()})
        t["se_bp"] = t["std_%"] * 100 / np.sqrt(t["n"])
        frames.append(t)
    table = pd.concat(frames, ignore_index=True)
    table.attrs["overall_std_%"] = 100 * r.std()
    table.attrs["overall_mean_bp"] = 1e4 * r.mean()

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), gridspec_kw={"width_ratios": [24, 7]}, sharey="row")
    for j, key in enumerate(("hour", "weekday")):
        t = table[table.by == key]
        x = np.arange(len(t))
        a = axes[0, j]
        a.bar(x, t["mean_bp"], width=0.8, color=C_TRAIN, yerr=2 * t["se_bp"], ecolor=mf.C_FLAT,
              error_kw={"lw": 0.8, "capsize": 0}, label="mean ± 2 s.e.")
        a.axhline(0, color=mf.C_FLAT, lw=0.8)
        a.set(title=f"Mean hourly return by {key}" + (" (UTC)" if key == "hour" else ""),
              ylabel="mean log return (bp)" if j == 0 else None)
        b = axes[1, j]
        b.bar(x, t["std_%"], width=0.8, color=C_TRAIN)
        b.axhline(table.attrs["overall_std_%"], color=mf.C_FLAT, ls="--", lw=1.2, label="all hours")
        b.set(title=f"Volatility (std of hourly return) by {key}", ylabel="std (%)" if j == 0 else None,
              xlabel="hour of day (UTC)" if key == "hour" else "weekday")
        for ax in (a, b):
            ax.set_xticks(x, [str(v) for v in t["bucket"]], fontsize=8 if key == "hour" else 10)
    axes[0, 0].legend(loc="upper left")
    axes[1, 0].legend(loc="upper left")
    fig.suptitle("Default train split: hourly returns by time bucket", y=1.0)
    fig.tight_layout()
    return mf._save(fig, out, "01_seasonality"), table


def fig_feature_correlations(out: Path = DEFAULT_OUT):
    """Spearman correlation of the union of all feature sets' columns on the default train split."""
    train = all_features(normalize=False)["train"]
    corr = train.corr(method="spearman")
    corr.index = corr.columns = [_short(c) for c in corr.columns]
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.55 * n + 3, 0.55 * n + 1.5))
    im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(n), corr.index, fontsize=9)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            v = corr.iat[i, j]
            if i != j and abs(v) >= 0.5:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=mf.C_TEXT)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Spearman ρ")
    ax.set_title(f"Feature correlations, default train split ({len(train):,} h; |ρ| ≥ 0.5 labelled)")
    fig.tight_layout()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().rename("spearman").reset_index()
    pairs.columns = ["feature_a", "feature_b", "spearman"]
    pairs = pairs.reindex(pairs["spearman"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    pairs.attrs["matrix"] = corr
    return mf._save(fig, out, "01_feature_correlations"), pairs


def fig_feature_drift(out: Path = DEFAULT_OUT):
    """Train-fitted z-scores (default config, no clip): val mean / std, and |z| > 5 share on train and val."""
    z = all_features(normalize=True)
    rows = []
    for col in z["train"].columns:
        tr, va = z["train"][col], z["val"][col]
        rows.append({"feature": _short(col), "val_mean_z": va.mean(), "val_std_z": va.std(),
                     "train_n_abs_gt5": int((tr.abs() > OUTLIER_Z).sum()),
                     "train_share_abs_gt5_%": 100 * float((tr.abs() > OUTLIER_Z).mean()),
                     "val_n_abs_gt5": int((va.abs() > OUTLIER_Z).sum()),
                     "val_share_abs_gt5_%": 100 * float((va.abs() > OUTLIER_Z).mean()),
                     "train_max_abs_z": float(tr.abs().max()), "val_max_abs_z": float(va.abs().max())})
    table = pd.DataFrame(rows)
    table.attrs["hours"] = {"train": len(z["train"]), "val": len(z["val"])}

    y = np.arange(len(table))[::-1]
    fig, axes = plt.subplots(1, 4, figsize=(17, 0.32 * len(table) + 2), sharey=True)
    a, b, c, d = axes
    a.axvline(0, color=mf.C_FLAT, lw=1, ls="--")
    a.scatter(table["val_mean_z"], y, color=C_VAL, s=40, zorder=3)
    a.set(title="val mean of z (train = 0)", xlabel="mean z")
    b.axvline(1, color=mf.C_FLAT, lw=1, ls="--")
    b.scatter(table["val_std_z"], y, color=C_VAL, s=40, zorder=3)
    b.set(title="val std of z (train = 1)", xlabel="std z")
    c.scatter(table["train_share_abs_gt5_%"], y + 0.15, color=C_TRAIN, s=40, zorder=3, label="train")
    c.scatter(table["val_share_abs_gt5_%"], y - 0.15, color=C_VAL, s=40, marker="D", zorder=3, label="val")
    c.set(title=f"share of hours with |z| > {OUTLIER_Z:g} (%)", xlabel="% of hours")
    c.legend(loc="lower right")
    d.axvline(OUTLIER_Z, color=mf.C_FLAT, lw=1, ls="--", label=f"clip ±{OUTLIER_Z:g} (W10)")
    d.scatter(table["train_max_abs_z"], y + 0.15, color=C_TRAIN, s=40, zorder=3, label="train")
    d.scatter(table["val_max_abs_z"], y - 0.15, color=C_VAL, s=40, marker="D", zorder=3, label="val")
    d.set(title="max |z|", xlabel="max |z|")
    d.legend(loc="lower right")
    a.set_yticks(y, table["feature"], fontsize=9)
    fig.suptitle("Train → val drift of the train-fitted z-scores (default split, no clip)", y=1.0)
    fig.tight_layout()
    return mf._save(fig, out, "01_feature_drift"), table


FIGS = [fig_price_regimes, fig_return_distribution, fig_rolling_vol, fig_seasonality,
        fig_feature_correlations, fig_feature_drift]


def make_all(out: Path = DEFAULT_OUT) -> dict[str, tuple[Path, pd.DataFrame]]:
    return {f.__name__: f(out) for f in FIGS}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    for name, (path, table) in make_all(a.out).items():
        print(f"{name}: {path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
