"""Single seeds vs seed ensembles report (W7), final weights, val only.

    .venv/bin/python -m src.ensemble_report --root runs/wf3 --configs dqn_baseline dqn_dueling_gamma0999
        [--seeds 0 ... 14] [--out results/ensembles_wf3.md] [--csv results/ensembles_wf3.csv]

Input (nothing is evaluated here): root/fold<k>/<name>/seed<s>/summary.json (final_val_* metrics,
src.sweep --folds) and the ensembles of src.ensemble_eval in
root/fold<k>/<name>/<ensemble_dir_name("final", mode, seeds)>/summary.json for every seed set in
ENSEMBLE_SETS (0-4, 5-9, 10-14, 5-14) x mode (mean_q, vote). An ensemble summary must name exactly
the expected members (and mode, if recorded); otherwise ValueError. Missing runs / ensembles are
shown as missing (n/a in the numbers).

Per config, per fold and "mean over folds" (metrics: val excess return, val Sharpe, val n_trades):
- single seeds (--seeds, default 0-14; status ok or diverged with a finite value): n, mean ± std
  (ddof=1), min, max, mean of seeds 0-4 / 5-9 / 10-14, and the mean absolute pairwise difference of
  excess return between two single seeds. In the "mean over folds" row the unit is a seed's mean
  over all folds (only seeds present in every fold), and all these statistics are over those.
- ensembles: excess, Sharpe, trades per fold; mean over folds (only if present in every fold);
  ensemble gain = ensemble excess - mean excess of its own members in that fold (mean row: mean of
  the per-fold gains, n/a unless every fold has a gain). If a member's single-seed result is not
  available the gain is n/a with the reason: "members not in --seeds" (the report's --seeds
  excludes it) or "member result missing" (its run is missing / failed / has no value). Positive
  folds k/n and whether k >= 2/3 of the folds; whether the mean over folds is above always-flat's
  mean over folds.
- ensemble gaps (W7 criteria 2 and 3), per mode: |A - B| of val excess for the three disjoint 5-seed
  pairs (0-4 vs 5-9, 0-4 vs 10-14, 5-9 vs 10-14) and their mean (only if all three exist), and the
  10-seed vs 5-seed gap |s5-14 - s0-4|; next to the mean |difference| between two single seeds and
  |mean of single seeds 0-4 - mean of single seeds 5-9|. A gap with a missing ensemble is missing.
  In the "mean over folds" row every gap is the |difference of the two fold-mean values| (e.g.
  |fold-mean(s0-4) - fold-mean(s5-9)|), not the mean of the per-fold gaps; this is consistent with
  the single-seed pairwise column there, which uses each seed's fold-mean.
- reference: market (buy & hold) return per fold and always-flat excess = -market.

The CSV is tidy: config_name, fold (k or "mean"), variant (market / always_flat / single /
ensemble / ensemble_diff), seeds (seed spec, "A vs B" for diffs), mode, metric, stat, value.
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import pandas as pd

from src.agents.ensemble import MODES, ensemble_dir_name, seed_spec
from src.walkforward_report import _f, _num, _pct, _read, fold_dirs

COMPLETED = ("ok", "diverged")
ALL_SEEDS = tuple(range(15))
SEED_GROUPS = ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (10, 11, 12, 13, 14))
ENSEMBLE_SETS = SEED_GROUPS + (tuple(range(5, 15)),)
DISJOINT_PAIRS = tuple(itertools.combinations(SEED_GROUPS, 2))   # (0-4, 5-9) first
TEN_VS_FIVE = (tuple(range(5, 15)), SEED_GROUPS[0])              # |s5-14 - s0-4|
GAP_PAIRS = DISJOINT_PAIRS + (TEN_VS_FIVE,)
DISJOINT_MEAN = "disjoint_mean"
METRICS = ("val_excess_return", "val_sharpe", "val_n_trades")
WEIGHTS = "final"
MEAN = "mean"


def _nan_mean(values) -> float:
    v = [x for x in values if not math.isnan(x)]
    return sum(v) / len(v) if v else math.nan


def _std(values) -> float:
    v = pd.Series(values, dtype=float).dropna()
    return float(v.std(ddof=1)) if len(v) > 1 else math.nan


def mean_abs_pairwise_diff(values) -> float:
    v = [x for x in values if not math.isnan(x)]
    pairs = list(itertools.combinations(v, 2))
    return sum(abs(a - b) for a, b in pairs) / len(pairs) if pairs else math.nan


# --- collect ---------------------------------------------------------------------------------

def collect_singles(root: Path, configs, seeds=ALL_SEEDS) -> pd.DataFrame:
    """One row per (config, fold, seed): status, final val metrics (NaN unless ok/diverged), market."""
    rows = []
    for k, fdir in fold_dirs(root).items():
        for name in configs:
            for seed in seeds:
                s = _read(fdir / name / f"seed{seed}" / "summary.json") or {}
                status = s.get("status") or "missing"
                row = {"config_name": name, "fold": k, "seed": int(seed), "status": status}
                for m in METRICS:
                    row[m] = _num(s.get(f"final_{m}")) if status in COMPLETED else math.nan
                mkt = _num(s.get("val_market_return"))
                row["val_market_return"] = mkt if not math.isnan(mkt) else _num(s.get("final_val_market_return"))
                rows.append(row)
    return pd.DataFrame(rows, columns=["config_name", "fold", "seed", "status", *METRICS, "val_market_return"])


def collect_ensembles(root: Path, configs, sets=ENSEMBLE_SETS, modes=MODES) -> pd.DataFrame:
    """One row per (config, fold, seed set, mode); present False if its summary.json is missing."""
    rows = []
    for k, fdir in fold_dirs(root).items():
        for name in configs:
            for seeds in sets:
                for mode in modes:
                    path = fdir / name / ensemble_dir_name(WEIGHTS, mode, seeds) / "summary.json"
                    s = _read(path)
                    if s is not None:
                        if sorted(s.get("members") or []) != sorted(seeds):
                            raise ValueError(f"{path}: members {s.get('members')} != expected {sorted(seeds)}")
                        if s.get("mode", "mean_q") != mode or s.get("weights", WEIGHTS) != WEIGHTS:
                            raise ValueError(f"{path}: mode/weights {s.get('mode')}/{s.get('weights')} "
                                             f"!= expected {mode}/{WEIGHTS}")
                    ok = s is not None and s.get("status", "ok") == "ok"
                    row = {"config_name": name, "fold": k, "seeds": seed_spec(seeds), "members": tuple(seeds),
                           "mode": mode, "present": ok}
                    for m in METRICS + ("val_market_return",):
                        row[m] = _num(s.get(m)) if ok else math.nan
                    rows.append(row)
    return pd.DataFrame(rows, columns=["config_name", "fold", "seeds", "members", "mode", "present", *METRICS,
                                       "val_market_return"])


def market_by_fold(singles: pd.DataFrame, ens: pd.DataFrame, folds) -> dict[int, float]:
    """Buy & hold val return per fold (the median of the values found; identical across runs)."""
    out = {}
    for k in folds:
        v = pd.concat([singles.loc[singles.fold == k, "val_market_return"],
                       ens.loc[ens.fold == k, "val_market_return"]]).dropna()
        out[int(k)] = float(v.median()) if len(v) else math.nan
    return out


# --- summarize -------------------------------------------------------------------------------

def _single_stats(table: pd.DataFrame) -> dict:
    """table: index seed, columns METRICS (one fold, or seed means over folds)."""
    ex = table["val_excess_return"]
    out = {"n": int(ex.notna().sum())}
    for m in METRICS:
        v = table[m].dropna()
        out[m] = {"mean": float(v.mean()) if len(v) else math.nan, "std": _std(v),
                  "min": float(v.min()) if len(v) else math.nan, "max": float(v.max()) if len(v) else math.nan}
    out["groups"] = {seed_spec(g): _nan_mean([ex.get(s, math.nan) for s in g]) for g in SEED_GROUPS}
    out["group_counts"] = {seed_spec(g): sum(not math.isnan(ex.get(s, math.nan)) for s in g) for g in SEED_GROUPS}
    out["pairwise"] = mean_abs_pairwise_diff(ex.tolist())
    a, b = (out["groups"][seed_spec(g)] for g in DISJOINT_PAIRS[0])
    out["group_diff"] = abs(a - b)
    return out


def _gain(row_excess: float, members, by_fold_k: pd.DataFrame, seeds: set) -> tuple[float, str | None]:
    """(ensemble excess - mean excess of its members, reason if n/a)."""
    excluded = [s for s in members if s not in seeds]
    if excluded:
        return math.nan, f"members {seed_spec(excluded)} not in --seeds"
    mem = by_fold_k["val_excess_return"].reindex(list(members))
    if mem.isna().any():
        return math.nan, f"member result missing ({seed_spec(mem.index[mem.isna()])})"
    return row_excess - float(mem.mean()), None


def summarize(singles: pd.DataFrame, ens: pd.DataFrame, folds, market: dict[int, float]) -> dict:
    flat = {k: -market[k] for k in folds}
    flat_mean = _nan_mean(list(flat.values())) if all(not math.isnan(v) for v in flat.values()) else math.nan
    out = {}
    for name in dict.fromkeys(singles["config_name"]):
        g = singles[singles.config_name == name]
        seeds = set(int(s) for s in g["seed"])
        by_fold = {k: g[g.fold == k].set_index("seed")[list(METRICS)] for k in folds}
        complete = pd.concat(by_fold.values(), keys=folds).groupby(level=1)
        seed_means = complete.mean().where(complete.count() == len(folds))   # seeds missing a fold -> NaN
        r = {"single": {k: _single_stats(t) for k, t in by_fold.items()},
             "status": g["status"].value_counts().to_dict(), "ens": {}, "diff": {}}
        r["single"][MEAN] = _single_stats(seed_means)
        e = ens[ens.config_name == name]
        for (spec, mode), eg in e.groupby(["seeds", "mode"], sort=False):
            members = eg["members"].iloc[0]
            cell = {}
            for k in folds:
                row = eg[eg.fold == k].iloc[0]
                if not row["present"]:
                    cell[k] = None
                    continue
                gain, note = _gain(float(row["val_excess_return"]), members, by_fold[k], seeds)
                cell[k] = {**{m: float(row[m]) for m in METRICS}, "gain": gain, "gain_note": note}
            present = [cell[k] for k in folds if cell[k] is not None]
            full = len(present) == len(folds)
            mean = {m: _nan_mean([c[m] for c in present]) if full else math.nan for m in METRICS}
            gains = [c["gain"] for c in present]
            mean["gain"] = _nan_mean(gains) if full and not any(math.isnan(x) for x in gains) else math.nan
            notes = sorted({c["gain_note"] for c in present if c["gain_note"]})
            mean["gain_note"] = "; ".join(notes) if full and notes else None
            cell[MEAN] = mean
            n_pos = sum(c["val_excess_return"] > 0 for c in present)
            cell["positive"] = (n_pos, len(present)) if full else None
            cell["pos_2of3"] = (n_pos >= 2 * len(folds) / 3) if full else None
            cell["above_flat"] = (mean["val_excess_return"] > flat_mean) if full and not math.isnan(flat_mean) \
                else None
            r["ens"][(spec, mode)] = cell
        for mode in MODES:
            for a, b in GAP_PAIRS:
                ca, cb = r["ens"].get((seed_spec(a), mode), {}), r["ens"].get((seed_spec(b), mode), {})
                d = {}
                for k in list(folds) + [MEAN]:   # MEAN: |difference of the two fold-mean values|
                    xa, xb = ca.get(k), cb.get(k)
                    va = xa["val_excess_return"] if xa else math.nan
                    vb = xb["val_excess_return"] if xb else math.nan
                    d[k] = None if math.isnan(va) or math.isnan(vb) else abs(va - vb)   # None = missing
                r["diff"][(seed_spec(a), seed_spec(b), mode)] = d
            r["diff"][(DISJOINT_MEAN, mode)] = {
                k: None if any(r["diff"][(seed_spec(a), seed_spec(b), mode)][k] is None for a, b in DISJOINT_PAIRS)
                else sum(r["diff"][(seed_spec(a), seed_spec(b), mode)][k] for a, b in DISJOINT_PAIRS) / len(DISJOINT_PAIRS)
                for k in list(folds) + [MEAN]}
        out[name] = r
    return out


def build(root, configs, seeds=ALL_SEEDS):
    root = Path(root)
    folds = list(fold_dirs(root))
    if not folds:
        raise ValueError(f"no fold<k> dirs under {root}")
    singles = collect_singles(root, configs, seeds)
    ens = collect_ensembles(root, configs)
    market = market_by_fold(singles, ens, folds)
    return summarize(singles, ens, folds, market), market, folds


# --- output ----------------------------------------------------------------------------------

def _rows(folds):
    return [(k, f"fold {k}") for k in folds] + [(MEAN, "mean over folds")]


def _ens_label(spec, mode):
    return f"s{spec} {mode}"


def _yn(x):
    return "missing" if x is None else ("yes" if x else "no")


def markdown(summ: dict, market: dict[int, float], folds, seeds=ALL_SEEDS) -> str:
    flat = {k: 0.0 - market[k] for k in folds}
    flat[MEAN] = _nan_mean([flat[k] for k in folds]) if all(not math.isnan(flat[k]) for k in folds) else math.nan
    mkt = dict(market, **{MEAN: _nan_mean([market[k] for k in folds])})
    lines = ["Final weights, val. Excess = portfolio − buy & hold return; always-flat excess = −market.", "",
             "## Reference", "", "| | " + " | ".join(lbl for _, lbl in _rows(folds)) + " |",
             "|---|" + "---:|" * (len(folds) + 1),
             "| market (buy & hold) | " + " | ".join(_pct(mkt[k]) for k, _ in _rows(folds)) + " |",
             "| always-flat excess | " + " | ".join(_pct(flat[k]) for k, _ in _rows(folds)) + " |"]
    for name, r in summ.items():
        st = ", ".join(f"{k} {v}" for k, v in sorted(r["status"].items()))
        lines += ["", f"## {name}", "", f"Single-seed runs (seeds {seed_spec(seeds)}): {st}.", "",
                  "### Single seeds", "",
                  "| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff "
                  "| Sharpe mean ± std | trades |", "|---|" + "---:|" * 10]
        for k, lbl in _rows(folds):
            s = r["single"][k]
            ex = s["val_excess_return"]
            lines.append(f"| {lbl} | {s['n']} | {_pct(ex['mean'], ex['std'])} | {_pct(ex['min'])} | {_pct(ex['max'])} | "
                         + " | ".join(f"{_pct(s['groups'][seed_spec(g)])} (n={s['group_counts'][seed_spec(g)]})"
                                      for g in SEED_GROUPS)
                         + f" | {_abs_pct(s['pairwise'])} | {_f(s['val_sharpe']['mean'], s['val_sharpe']['std'])} "
                         f"| {_plain0(s['val_n_trades']['mean'])} |")
        lines += ["", "### Ensembles: val excess (Sharpe, trades)", "",
                  "| ensemble | " + " | ".join(lbl for _, lbl in _rows(folds)) + " |",
                  "|---|" + "---:|" * (len(folds) + 1)]
        for (spec, mode), c in r["ens"].items():
            cells = []
            for k, _ in _rows(folds):
                x = c[k]
                cells.append("missing" if x is None or math.isnan(x["val_excess_return"]) else
                             f"{_pct(x['val_excess_return'])} ({_f(x['val_sharpe'])}, {_plain0(x['val_n_trades'])})")
            lines.append(f"| {_ens_label(spec, mode)} | " + " | ".join(cells) + " |")
        lines += ["", "### Ensemble gain (ensemble − mean of its own members) and decision-rule checks", "",
                  "| ensemble | " + " | ".join(f"gain {lbl}" for _, lbl in _rows(folds))
                  + " | positive folds | ≥ 2/3 positive | mean above always-flat |",
                  "|---|" + "---:|" * (len(folds) + 4)]
        for (spec, mode), c in r["ens"].items():
            gains = ["missing" if c[k] is None else _gain_cell(c[k]) for k in folds] + [_gain_cell(c[MEAN])]
            pos = "missing" if c["positive"] is None else f"{c['positive'][0]}/{c['positive'][1]}"
            lines.append(f"| {_ens_label(spec, mode)} | " + " | ".join(gains)
                         + f" | {pos} | {_yn(c['pos_2of3'])} | {_yn(c['above_flat'])} |")
        disj = [(seed_spec(a), seed_spec(b)) for a, b in DISJOINT_PAIRS]
        ten = (seed_spec(TEN_VS_FIVE[0]), seed_spec(TEN_VS_FIVE[1]))
        lines += ["", "### Ensemble gaps vs single seeds: |difference| of val excess", "",
                  "Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).",
                  "", "| mode | | " + " | ".join(f"\\|s{a} − s{b}\\|" for a, b in disj)
                  + " | mean of the 3 disjoint gaps | 10 vs 5: " + f"\\|s{ten[0]} − s{ten[1]}\\|"
                  + " | single seeds: mean pairwise \\|diff\\| | single seeds: \\|mean s0-4 − mean s5-9\\| |",
                  "|---|---|" + "---:|" * (len(disj) + 4)]
        for mode in MODES:
            for k, lbl in _rows(folds):
                cells = [_gap(r["diff"][(a, b, mode)][k]) for a, b in disj]
                cells += [_gap(r["diff"][(DISJOINT_MEAN, mode)][k]), _gap(r["diff"][(*ten, mode)][k])]
                s = r["single"][k]
                lines.append(f"| {mode} | {lbl} | " + " | ".join(cells)
                             + f" | {_abs_pct(s['pairwise'])} | {_abs_pct(s['group_diff'])} |")
    return "\n".join(lines) + "\n"


def _gap(x):
    return "missing" if x is None else _abs_pct(x)


def _gain_cell(c):
    if math.isnan(c["gain"]) and c.get("gain_note"):
        return f"n/a ({c['gain_note']})"
    return _pct(c["gain"])


def _abs_pct(x):
    return "n/a" if math.isnan(x) else f"{x * 100:.1f} pp"


def _plain0(x):
    return "n/a" if math.isnan(x) else f"{x:.0f}"


def tidy(summ: dict, market: dict[int, float], folds, seeds=ALL_SEEDS) -> pd.DataFrame:
    rows = []

    def add(name, fold, variant, seeds_, mode, metric, stat, value):
        rows.append({"config_name": name, "fold": fold, "variant": variant, "seeds": seeds_, "mode": mode,
                     "metric": metric, "stat": stat, "value": value})
    for k in folds:
        add("market", k, "market", None, None, "val_market_return", "value", market[k])
        add("always_flat", k, "always_flat", None, None, "val_excess_return", "value", -market[k])
    add("market", MEAN, "market", None, None, "val_market_return", "mean_over_folds",
        _nan_mean([market[k] for k in folds]))
    add("always_flat", MEAN, "always_flat", None, None, "val_excess_return", "mean_over_folds",
        _nan_mean([-market[k] for k in folds]))
    for name, r in summ.items():
        for k, _ in _rows(folds):
            s = r["single"][k]
            add(name, k, "single", seed_spec(seeds), None, "val_excess_return", "n", s["n"])
            for m in METRICS:
                for stat, v in s[m].items():
                    add(name, k, "single", seed_spec(seeds), None, m, stat, v)
            for spec, v in s["groups"].items():
                add(name, k, "single", spec, None, "val_excess_return", "mean", v)
                add(name, k, "single", spec, None, "val_excess_return", "n", s["group_counts"][spec])
            add(name, k, "single", seed_spec(seeds), None, "val_excess_return", "mean_abs_pairwise_diff", s["pairwise"])
            add(name, k, "single", " vs ".join(seed_spec(g) for g in DISJOINT_PAIRS[0]), None, "val_excess_return",
                "abs_diff_of_group_means", s["group_diff"])
        for (spec, mode), c in r["ens"].items():
            for k in folds:
                if c[k] is None:
                    add(name, k, "ensemble", spec, mode, "status", "missing", math.nan)
                    continue
                for m in METRICS + ("gain",):
                    add(name, k, "ensemble", spec, mode, "ensemble_gain" if m == "gain" else m, "value", c[k][m])
            for m in METRICS + ("gain",):
                add(name, MEAN, "ensemble", spec, mode, "ensemble_gain" if m == "gain" else m, "mean_over_folds",
                    c[MEAN][m])
            if c["positive"] is not None:
                add(name, MEAN, "ensemble", spec, mode, "positive_folds", "k", c["positive"][0])
                add(name, MEAN, "ensemble", spec, mode, "positive_folds", "n", c["positive"][1])
                add(name, MEAN, "ensemble", spec, mode, "positive_2of3", "value", int(c["pos_2of3"]))
            if c["above_flat"] is not None:
                add(name, MEAN, "ensemble", spec, mode, "above_always_flat", "value", int(c["above_flat"]))
        for key, d in r["diff"].items():
            label = "mean of disjoint 5-seed pairs" if key[0] == DISJOINT_MEAN else f"{key[0]} vs {key[1]}"
            for k, v in d.items():
                add(name, k, "ensemble_diff", label, key[-1], "val_excess_return",
                    "missing" if v is None else "abs_diff", math.nan if v is None else v)
    return pd.DataFrame(rows, columns=["config_name", "fold", "variant", "seeds", "mode", "metric", "stat", "value"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Single seeds vs seed ensembles (W7), final weights, val.")
    p.add_argument("--root", required=True, help="e.g. runs/wf3")
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(ALL_SEEDS), help="single seeds (default 0-14)")
    p.add_argument("--out", default=None, help="write the markdown here")
    p.add_argument("--csv", default=None, help="write the tidy CSV here")
    args = p.parse_args(argv)
    summ, market, folds = build(args.root, args.configs, args.seeds)
    md = f"# Seed ensembles vs single seeds ({Path(args.root).name})\n\n" + markdown(summ, market, folds, args.seeds)
    print(md, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md)
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        tidy(summ, market, folds, args.seeds).to_csv(args.csv, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
