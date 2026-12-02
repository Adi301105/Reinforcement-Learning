"""Walk-forward report (W6): per config, final / best / ensemble val results over folds x seeds.

    .venv/bin/python -m src.walkforward_report --root runs/wf3 [--configs name ...] [--seeds 0 1 2 3 4]
        [--parent-map child=parent ...] [--out results/walkforward_wf3.md] [--csv results/walkforward_wf3.csv]

Input: root/fold<k>/<name>/seed<s>/summary.json (src.sweep --folds) and
root/fold<k>/<name>/ensemble_final/summary.json (src.ensemble_eval). The folds are the fold<k>
dirs under root; the expected seeds are --seeds (default 0..4), so a missing run shows up as
"missing". A config's parent is the `parent` field of its summaries; --parent-map entries
(comma or space separated "child=parent") override it.

Per config (only ok / diverged runs enter the numbers; null values, e.g. a diverged run's final
metrics, are skipped; std = sample std, ddof=1):
- final and best val excess return and val Sharpe: mean ± std over all (fold, seed) pairs, and
  per fold;
- beats parent: number of (fold, seed) pairs whose final val excess return is greater than the
  parent's on the same (fold, seed), out of the pairs where both exist ("k/n");
- final val n_trades mean, final val share of steps short (position -1) mean, final train - val
  Sharpe gap mean;
- ensemble (final weights): val excess and Sharpe per fold and their mean over folds, and per fold
  whether it beats the parent's ensemble on val excess return;
- run status counts.
Plus one table of the market (buy & hold) val return per fold.

The CSV is tidy: one row per (config_name, parent, fold, variant, metric, stat) with a value;
fold = "all" for pooled numbers, variant in final / best / ensemble_final / runs / market.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

COMPLETED = ("ok", "diverged")
STATUSES = ("ok", "diverged", "failed", "missing")


def _num(x) -> float:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else math.nan


def _read(path: Path) -> dict | None:
    try:
        s = json.loads(path.read_text())
        return s if isinstance(s, dict) else None
    except (OSError, ValueError):
        return None


def fold_dirs(root: Path) -> dict[int, Path]:
    return dict(sorted((int(d.name[4:]), d) for d in Path(root).iterdir()
                       if d.is_dir() and re.fullmatch(r"fold\d+", d.name)))


def parse_parent_map(items) -> dict[str, str]:
    out = {}
    for item in items or []:
        for pair in filter(None, item.split(",")):
            if "=" not in pair:
                raise ValueError(f"--parent-map entry {pair!r} is not child=parent")
            child, parent = (x.strip() for x in pair.split("=", 1))
            out[child] = parent
    return out


def collect_runs(root: Path, seeds, configs=None) -> pd.DataFrame:
    """One row per (config, fold, seed): status + the metrics used below (missing -> status missing)."""
    folds = fold_dirs(root)
    names = sorted({d.name for f in folds.values() for d in f.iterdir() if d.is_dir()})
    if configs is not None:
        names = [n for n in configs]
    rows = []
    for name in names:
        for k, fdir in folds.items():
            for seed in seeds:
                s = _read(fdir / name / f"seed{seed}" / "summary.json")
                row = {"config_name": name, "fold": k, "seed": int(seed),
                       "status": (s or {}).get("status") or "missing", "parent": (s or {}).get("parent")}
                for p in ("final_", "best_"):
                    row[f"{p}val_excess_return"] = _num((s or {}).get(f"{p}val_excess_return"))
                    row[f"{p}val_sharpe"] = _num((s or {}).get(f"{p}val_sharpe"))
                row["final_val_n_trades"] = _num((s or {}).get("final_val_n_trades"))
                dist = (s or {}).get("final_val_action_dist")
                row["final_val_short_share"] = float(dist.get("-1", 0.0)) if isinstance(dist, dict) else math.nan
                row["final_sharpe_gap"] = _num((s or {}).get("final_train_sharpe")) - row["final_val_sharpe"]
                row["val_market_return"] = _num((s or {}).get("val_market_return"))
                if math.isnan(row["val_market_return"]):
                    row["val_market_return"] = _num((s or {}).get("final_val_market_return"))
                rows.append(row)
    return pd.DataFrame(rows)


def collect_ensembles(root: Path, configs, weights: str = "final") -> pd.DataFrame:
    rows = []
    for k, fdir in fold_dirs(root).items():
        for name in configs:
            s = _read(fdir / name / f"ensemble_{weights}" / "summary.json")
            rows.append({"config_name": name, "fold": k, "present": s is not None,
                         "members": (s or {}).get("members"),
                         "val_excess_return": _num((s or {}).get("val_excess_return")),
                         "val_sharpe": _num((s or {}).get("val_sharpe")),
                         "val_market_return": _num((s or {}).get("val_market_return"))})
    return pd.DataFrame(rows, columns=["config_name", "fold", "present", "members", "val_excess_return",
                                       "val_sharpe", "val_market_return"])


def resolve_parents(runs: pd.DataFrame, override: dict[str, str]) -> dict[str, str | None]:
    out = {}
    for name, g in runs.groupby("config_name", sort=False):
        found = {p for p in g["parent"] if isinstance(p, str)}
        if len(found) > 1:
            raise ValueError(f"{name}: summaries name different parents {sorted(found)}")
        out[name] = override.get(name, found.pop() if found else None)
    return out


def _mean_std(values) -> tuple[float, float, int]:
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    return (float(v.mean()) if len(v) else math.nan, float(v.std(ddof=1)) if len(v) > 1 else math.nan, len(v))


def summarize(runs: pd.DataFrame, ens: pd.DataFrame, parents: dict) -> dict:
    """{config: {...}} with every number of the report."""
    done = runs[runs["status"].isin(COMPLETED)]
    folds = sorted(runs["fold"].unique())
    out = {}
    for name in dict.fromkeys(runs["config_name"]):
        g, d = runs[runs.config_name == name], done[done.config_name == name]
        r = {"parent": parents.get(name), "counts": {s: int((g.status == s).sum()) for s in STATUSES},
             "n_pairs": len(g)}
        for p in ("final", "best"):
            for m in ("val_excess_return", "val_sharpe"):
                col = f"{p}_{m}"
                r[(p, m, "all")] = _mean_std(d[col])
                for k in folds:
                    r[(p, m, k)] = _mean_std(d.loc[d.fold == k, col])
        for col in ("final_val_n_trades", "final_val_short_share", "final_sharpe_gap"):
            r[col] = _mean_std(d[col])
        # seed-paired vs parent on final val excess return
        parent = r["parent"]
        if parent is not None and parent in set(runs.config_name):
            pd_ = done[done.config_name == parent].set_index(["fold", "seed"])["final_val_excess_return"]
            cd = d.set_index(["fold", "seed"])["final_val_excess_return"]
            both = pd.concat([cd.rename("c"), pd_.rename("p")], axis=1, join="inner").dropna()
            r["beats_parent"] = (int((both.c > both.p).sum()), len(both))
        else:
            r["beats_parent"] = None
        # ensemble
        e = ens[(ens.config_name == name) & ens.present]
        r["ens"] = {int(k): (float(x), float(s)) for k, x, s in zip(e.fold, e.val_excess_return, e.val_sharpe)}
        r["ens_mean"] = (_mean_std(e.val_excess_return)[0], _mean_std(e.val_sharpe)[0], len(e))
        if parent is not None:
            pe = ens[(ens.config_name == parent) & ens.present].set_index("fold")["val_excess_return"]
            r["ens_beats_parent"] = {int(k): bool(r["ens"][k][0] > pe[k]) for k in r["ens"]
                                     if k in pe.index and not math.isnan(pe[k]) and not math.isnan(r["ens"][k][0])}
        else:
            r["ens_beats_parent"] = {}
        out[name] = r
    return out


def market_by_fold(runs: pd.DataFrame, ens: pd.DataFrame) -> dict[int, float]:
    """Buy & hold val return per fold (identical for every run of a fold; the median of the values found)."""
    out = {}
    for k in sorted(runs["fold"].unique()):
        v = pd.concat([runs.loc[runs.fold == k, "val_market_return"],
                       ens.loc[ens.fold == k, "val_market_return"]]).dropna()
        out[int(k)] = float(v.median()) if len(v) else math.nan
    return out


# --- output ------------------------------------------------------------------------------------

def _pct(m, s=math.nan) -> str:
    if math.isnan(m):
        return "n/a"
    return f"{m * 100:+.1f}%" + ("" if math.isnan(s) else f" ± {s * 100:.1f}")


def _f(m, s=math.nan, digits=2) -> str:
    if math.isnan(m):
        return "n/a"
    return f"{m:+.{digits}f}" + ("" if math.isnan(s) else f" ± {s:.{digits}f}")


def _plain(m, digits) -> str:
    return "n/a" if math.isnan(m) else f"{m:.{digits}f}"


def markdown(summ: dict, market: dict[int, float], folds) -> str:
    folds = [int(k) for k in folds]
    lines = ["## Market (buy & hold) val return per fold", "",
             "| " + " | ".join(f"fold {k}" for k in folds) + " |", "|" + "---:|" * len(folds),
             "| " + " | ".join(_pct(market[k]) for k in folds) + " |", "",
             "## Final weights (mean ± std over folds x seeds)", "",
             "| config | parent | runs (ok/div/failed/missing) | val excess | val Sharpe | beats parent "
             "| trades | share short | train − val Sharpe gap |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in summ.items():
        c = r["counts"]
        bp = f"{r['beats_parent'][0]}/{r['beats_parent'][1]}" if r["beats_parent"] else "—"
        lines.append(f"| {name} | {r['parent'] or '—'} | {c['ok']}/{c['diverged']}/{c['failed']}/{c['missing']} "
                     f"| {_pct(*r[('final', 'val_excess_return', 'all')][:2])} "
                     f"| {_f(*r[('final', 'val_sharpe', 'all')][:2])} | {bp} "
                     f"| {_plain(r['final_val_n_trades'][0], 0)} | {_plain(r['final_val_short_share'][0], 2)} "
                     f"| {_f(r['final_sharpe_gap'][0])} |")
    for p, title in (("final", "Final weights"), ("best", "Best checkpoint (secondary)")):
        lines += ["", f"## {title} per fold (mean ± std over seeds)", "",
                  "| config | " + " | ".join(f"fold {k} excess | fold {k} Sharpe" for k in folds)
                  + " | all excess | all Sharpe |", "|---|" + "---:|" * (2 * len(folds) + 2)]
        for name, r in summ.items():
            cells = []
            for k in folds:
                cells += [_pct(*r[(p, "val_excess_return", k)][:2]), _f(*r[(p, "val_sharpe", k)][:2])]
            cells += [_pct(*r[(p, "val_excess_return", "all")][:2]), _f(*r[(p, "val_sharpe", "all")][:2])]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Seed ensemble (mean Q of the final weights), val", "",
              "| config | " + " | ".join(f"fold {k} excess | fold {k} Sharpe" for k in folds)
              + " | mean excess | mean Sharpe | beats parent's ensemble |", "|---|" + "---:|" * (2 * len(folds) + 3)]
    for name, r in summ.items():
        cells = []
        for k in folds:
            x, s = r["ens"].get(k, (math.nan, math.nan))
            cells += [_pct(x) if k in r["ens"] else "missing", _f(s) if k in r["ens"] else "missing"]
        beats = r["ens_beats_parent"]
        bp = (f"{sum(beats.values())}/{len(beats)} (" + ", ".join(f"f{k} {'yes' if v else 'no'}"
                                                              for k, v in beats.items()) + ")") if beats else "—"
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {_pct(r['ens_mean'][0])} | {_f(r['ens_mean'][1])} "
                     f"| {bp} |")
    return "\n".join(lines) + "\n"


def tidy(summ: dict, market: dict[int, float]) -> pd.DataFrame:
    rows = []

    def add(name, parent, fold, variant, metric, stat, value):
        rows.append({"config_name": name, "parent": parent, "fold": fold, "variant": variant, "metric": metric,
                     "stat": stat, "value": value})
    for k, v in market.items():
        add("market", None, k, "market", "val_market_return", "value", v)
    for name, r in summ.items():
        par = r["parent"]
        for s, n in r["counts"].items():
            add(name, par, "all", "runs", f"n_{s}", "count", n)
        for key, val in r.items():
            if isinstance(key, tuple):
                variant, metric, fold = key
                m, s, n = val
                add(name, par, fold, variant, metric, "mean", m)
                add(name, par, fold, variant, metric, "std", s)
                add(name, par, fold, variant, metric, "n", n)
        for col in ("final_val_n_trades", "final_val_short_share", "final_sharpe_gap"):
            add(name, par, "all", "final", col.removeprefix("final_"), "mean", r[col][0])
        if r["beats_parent"]:
            add(name, par, "all", "final", "beats_parent", "k", r["beats_parent"][0])
            add(name, par, "all", "final", "beats_parent", "n", r["beats_parent"][1])
        for k, (x, s) in r["ens"].items():
            add(name, par, k, "ensemble_final", "val_excess_return", "value", x)
            add(name, par, k, "ensemble_final", "val_sharpe", "value", s)
            if k in r["ens_beats_parent"]:
                add(name, par, k, "ensemble_final", "beats_parent_ensemble", "value", int(r["ens_beats_parent"][k]))
        add(name, par, "all", "ensemble_final", "val_excess_return", "mean_over_folds", r["ens_mean"][0])
        add(name, par, "all", "ensemble_final", "val_sharpe", "mean_over_folds", r["ens_mean"][1])
    return pd.DataFrame(rows)


def build(root, seeds=(0, 1, 2, 3, 4), configs=None, parent_map=None):
    root = Path(root)
    runs = collect_runs(root, list(seeds), configs)
    if runs.empty:
        raise ValueError(f"no fold<k>/<config> runs under {root}")
    names = list(dict.fromkeys(runs["config_name"]))
    ens = collect_ensembles(root, names)
    parents = resolve_parents(runs, parent_map or {})
    summ = summarize(runs, ens, parents)
    market = market_by_fold(runs, ens)
    return summ, market, sorted(runs["fold"].unique()), runs, ens


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Walk-forward report over folds x seeds.")
    p.add_argument("--root", required=True, help="e.g. runs/wf3")
    p.add_argument("--configs", nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--parent-map", nargs="+", default=None, help="child=parent[,child=parent...] overrides")
    p.add_argument("--out", default=None, help="write the markdown here")
    p.add_argument("--csv", default=None, help="write the tidy CSV here")
    args = p.parse_args(argv)
    summ, market, folds, _, _ = build(args.root, args.seeds, args.configs, parse_parent_map(args.parent_map))
    md = f"# Walk-forward report ({Path(args.root).name})\n\n" + markdown(summ, market, folds)
    print(md, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md)
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        tidy(summ, market).to_csv(args.csv, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
