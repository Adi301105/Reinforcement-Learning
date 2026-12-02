"""Rebuild the experiment log and its aggregate table from every runs/**/summary.json (issue #2).

    .venv/bin/python -m scripts.collect_results [--runs runs] [--out results/experiments.csv]
        [--agg-out results/experiments_agg.csv]

Run from the repo root. Read-only on --runs.

1. --out (the experiment log): one row per summary.json found under --runs, i.e. one per run
   (config x seed, x fold for walk-forward runs), plus one per ensemble summary
   (runs/<fold_set>/fold<k>/<config>/ensemble_*/summary.json, src.ensemble_eval) and one per final
   run (runs/final/<config>/seed<s>/summary.json, src.final). Columns: the
   contract's experiment-log columns first, in contract order (CONTRACT_COLUMNS), then
   `run_kind` and `path` (the
   summary.json path relative to --runs), then every other key found in the summaries: the
   src.run_summary.SUMMARY_KEYS extras in that order, then any unknown key alphabetically.
   Missing values are empty cells; dicts / lists (action_dist, members) are compact JSON;
   floats are written with repr (exact). Failed / diverged runs are kept. Rows are sorted by
   (fold_set, fold, config_name, run_kind, seed, path), so a rerun on the same runs writes
   byte-identical files.
   run_kind, from the summary's own fields (not its path): "ensemble" if it has a `members` list
   (src.ensemble_eval), "final" if it has `train_end` (src.final writes it; src.train / src.sweep
   never do), else "seed".

2. --agg-out (the aggregate, also printed as a markdown table): one row per (fold_set, or
   "single" for single-window runs, config_name), over the run_kind "seed" runs only (ensembles
   are a different unit, see src.walkforward_report; final runs have no val split and are trained
   on other dates, so pooling them with the config's val runs would mix two things). n_runs / n_ok / n_diverged / n_failed count
   every run; the statistics use the completed runs, status "ok" or "diverged" (src.sweep.COMPLETED,
   the same run set as src.sweep and src.walkforward_report; "failed" runs are counted but never
   enter a statistic; null / non-finite values, e.g. a diverged run's final_*, are skipped;
   std = sample std, ddof=1, empty with fewer than 2 values). Per-run values come from
   src.sweep.run_row: best_* = the best checkpoint on val, final_* = the final weights, for val
   excess return, val Sharpe, val n_trades, val share at position -1, train Sharpe and the
   train - val Sharpe gap.
   Delta vs the parent config (the summaries' `parent`), for val excess return and val Sharpe of
   the best and final weights: pairs = (fold, seed) completed (ok or diverged) with a finite value
   in both the config and its parent within the same fold_set; delta_<m>_mean = mean over pairs of
   (config - parent), delta_<m>_n_pairs, delta_<m>_n_beat = pairs where config > parent.
   No parent, or no parent runs -> empty delta cells (n_pairs 0), not an error.

Malformed summary.json (not JSON, not an object, no string config_name, status not one of
ok / failed / diverged, or a seed run without an integer seed): every bad file is listed on stderr,
nothing is written, exit code 1. The same happens when the summaries contradict each other: runs
of one (fold_set, config) that disagree on parent / group / change, or two seed runs with the same
(fold_set, config, fold, seed). Both tables are computed before anything is written.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
from pathlib import Path

import pandas as pd

from src.run_summary import SUMMARY_KEYS
from src.sweep import COMPLETED, REPORT_METRICS, _fmt, run_row

CONTRACT_COLUMNS = (
    "run_id", "config_name", "parent", "group", "change", "algo", "seed", "git_commit", "timestamp", "device",
    "wall_time_s", "total_steps", "best_step", "val_portfolio_return", "val_market_return", "val_excess_return",
    "val_sharpe", "val_max_drawdown", "val_n_trades", "val_time_in_market", "val_action_dist",
    "train_last_return", "status", "notes",
)
DERIVED_COLUMNS = ("run_kind", "path")
STATUSES = ("ok", "diverged", "failed")
SINGLE = "single"  # fold_set label of single-window runs in the aggregate
# metrics of the aggregate: sweep.run_row columns, best_ and final_ for each REPORT_METRICS entry
AGG_METRICS = tuple(f"{p}{m}" for m, _ in REPORT_METRICS for p in ("best_", "final_"))
DELTA_METRICS = ("best_val_excess_return", "final_val_excess_return", "best_val_sharpe", "final_val_sharpe")


class MalformedSummaries(ValueError):
    what = "malformed summary.json"

    def __init__(self, problems: list[str]):
        super().__init__(f"{self.what}:\n" + "\n".join(f"  {p}" for p in problems))
        self.problems = problems


class ConflictingSummaries(MalformedSummaries):
    what = "summary.json files that contradict each other"


# --- reading -----------------------------------------------------------------------------------

def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_summary(s) -> str | None:
    """Why `s` (the parsed JSON) is not a usable summary, or None."""
    if not isinstance(s, dict):
        return f"not a JSON object ({type(s).__name__})"
    if not isinstance(s.get("config_name"), str) or not s["config_name"]:
        return "no config_name"
    if s.get("status") not in STATUSES:
        return f"status {s.get('status')!r} is not one of {', '.join(STATUSES)}"
    if "members" not in s and not _is_int(s.get("seed")):
        return f"seed {s.get('seed')!r} is not an integer"
    if s.get("fold") is not None and not _is_int(s["fold"]):
        return f"fold {s['fold']!r} is not an integer"
    return None


def read_summaries(runs) -> list[tuple[str, dict]]:
    """[(path relative to runs, summary)] of every runs/**/summary.json, in path order.
    MalformedSummaries lists every unusable file."""
    runs = Path(runs)
    if not runs.is_dir():
        raise FileNotFoundError(f"runs directory not found: {runs}")
    out, problems = [], []
    for f in sorted(runs.rglob("summary.json")):
        rel = f.relative_to(runs).as_posix()
        try:
            s = json.loads(f.read_text())
        except (OSError, ValueError) as e:  # UnicodeDecodeError and JSONDecodeError are ValueErrors
            problems.append(f"{f}: cannot be read as JSON ({e})")
            continue
        why = check_summary(s)
        if why:
            problems.append(f"{f}: {why}")
        else:
            out.append((rel, s))
    if problems:
        raise MalformedSummaries(problems)
    return out


# --- experiment log ----------------------------------------------------------------------------

def run_kind(s: dict) -> str:
    if "members" in s:
        return "ensemble"
    return "final" if "train_end" in s else "seed"


def log_columns(summaries) -> list[str]:
    seen = set().union(*(s.keys() for _, s in summaries)) if summaries else set()
    head = list(CONTRACT_COLUMNS) + list(DERIVED_COLUMNS)
    known = [k for k in SUMMARY_KEYS if k in seen and k not in head]
    other = sorted(seen - set(head) - set(known))
    return head + known + other


def _sort_key(item: tuple[str, dict]):
    rel, s = item
    fold, seed = s.get("fold"), s.get("seed")
    return (s.get("fold_set") or "", -1 if fold is None else fold, s["config_name"], run_kind(s),
            -1 if seed is None else seed, rel)


def cell(v) -> str:
    """One CSV cell: None -> "", bools lowercase, floats exact (repr), dicts / lists compact JSON."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (dict, list)):
        return json.dumps(v, separators=(",", ":"))
    return str(v)


def experiment_log(summaries) -> tuple[list[str], list[list[str]]]:
    cols = log_columns(summaries)
    rows = []
    for rel, s in sorted(summaries, key=_sort_key):
        full = {**s, "run_kind": run_kind(s), "path": rel}
        rows.append([cell(full.get(c)) for c in cols])
    return cols, rows


def write_csv(path, cols, rows) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    w.writerows(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buf.getvalue())


# --- aggregate ---------------------------------------------------------------------------------

def seed_runs(summaries) -> pd.DataFrame:
    """One row per single-seed run: fold_set ("single" if none), fold, config_name, parent, group,
    change, seed, status and the sweep.run_row metrics."""
    rows = []
    for rel, s in sorted(summaries, key=_sort_key):
        if run_kind(s) != "seed":
            continue
        r = run_row(s["config_name"], s["seed"], s, s.get("fold"))
        r.pop("kind")
        r.update(fold_set=s.get("fold_set") or SINGLE, parent=s.get("parent"), group=s.get("group"),
                 change=s.get("change"), path=rel)
        rows.append(r)
    cols = ["fold_set", "config_name", "parent", "group", "change", "fold", "seed", "status", *AGG_METRICS, "path"]
    df = pd.DataFrame(rows, columns=cols)
    df["fold"] = pd.to_numeric(df["fold"]).astype(float)  # NaN for single-window runs
    return df


def _mean_std(values: pd.Series) -> tuple[float, float]:
    v = pd.to_numeric(values, errors="coerce").dropna()
    return (float(v.mean()) if len(v) else math.nan, float(v.std(ddof=1)) if len(v) > 1 else math.nan)


def check_consistent(runs: pd.DataFrame) -> None:
    """ConflictingSummaries if a (fold_set, config) has runs that disagree on parent / group / change,
    or if two runs share (fold_set, config, fold, seed)."""
    problems = []
    for (fold_set, name), g in runs.groupby(["fold_set", "config_name"], sort=True):
        for what in ("parent", "group", "change"):
            vals = sorted({v for v in g[what] if isinstance(v, str)})
            if len(vals) > 1:
                problems.append(f"{fold_set} / {name}: runs disagree on {what}: {vals} "
                                f"({', '.join(g['path'])})")
    key = ["fold_set", "config_name", "fold", "seed"]
    dup = runs[runs.duplicated(key, keep=False)]
    for (fold_set, name, fold, seed), g in dup.groupby(key, sort=True, dropna=False):
        fold_txt = "" if pd.isna(fold) else f" fold {int(fold)}"
        problems.append(f"{fold_set} / {name}{fold_txt} seed {seed}: {len(g)} runs ({', '.join(g['path'])})")
    if problems:
        raise ConflictingSummaries(problems)


def _one(values: pd.Series) -> str | None:
    vals = sorted({v for v in values if isinstance(v, str)})
    return vals[0] if vals else None


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (fold_set, config); ConflictingSummaries first if the runs contradict each other."""
    check_consistent(runs)
    rows = []
    done = runs[runs["status"].isin(COMPLETED)]
    for (fold_set, name), g in runs.groupby(["fold_set", "config_name"], sort=True):
        row = {"fold_set": fold_set, "config_name": name,
               "parent": _one(g["parent"]), "group": _one(g["group"]), "change": _one(g["change"]),
               "n_runs": len(g), **{f"n_{s}": int((g["status"] == s).sum()) for s in STATUSES}}
        g_done = g[g["status"].isin(COMPLETED)]
        for m in AGG_METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = _mean_std(g_done[m])
        parent_done = done[(done["fold_set"] == fold_set) & (done["config_name"] == row["parent"])] \
            if row["parent"] else done.iloc[0:0]
        for m in DELTA_METRICS:
            mine = g_done.assign(fold=g_done["fold"].fillna(-1))[["fold", "seed", m]].dropna()
            theirs = parent_done.assign(fold=parent_done["fold"].fillna(-1))[["fold", "seed", m]].dropna()
            pairs = mine.merge(theirs, on=["fold", "seed"], suffixes=("", "_parent"), validate="one_to_one")
            d = pairs[m] - pairs[f"{m}_parent"]
            row[f"delta_{m}_mean"] = float(d.mean()) if len(d) else math.nan
            row[f"delta_{m}_n_pairs"] = len(d)
            row[f"delta_{m}_n_beat"] = int((d > 0).sum()) if len(d) else None
        rows.append(row)
    return pd.DataFrame(rows)


def agg_csv_rows(agg: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
    cols = list(agg.columns)
    rows = []
    for rec in agg.to_dict("records"):
        out = []
        for c in cols:
            v = rec[c]
            if isinstance(v, float) and math.isnan(v):
                v = None
            elif c.startswith("n_") or c.endswith(("_n_pairs", "_n_beat")):
                v = None if v is None else int(v)
            out.append(cell(v))
        rows.append(out)
    return cols, rows


def _delta(rec, m) -> str:
    n = rec[f"delta_{m}_n_pairs"]
    if not n:
        return ""
    return f"{rec[f'delta_{m}_mean']:+.3f} ({int(rec[f'delta_{m}_n_beat'])}/{int(n)})"


def markdown(agg: pd.DataFrame) -> str:
    head = ["fold_set", "config", "parent", "runs (ok/div/failed)", "best val excess", "final val excess", "best val Sharpe",
            "final val Sharpe", "final val n_trades", "final train−val Sharpe gap",
            "Δ final excess vs parent (beat/pairs)", "Δ best excess vs parent (beat/pairs)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * 3 + "---:|" * (len(head) - 3)]
    for rec in agg.to_dict("records"):
        ms = lambda m: _fmt(rec[f"{m}_mean"], rec[f"{m}_std"])  # noqa: E731
        lines.append("| " + " | ".join([
            rec["fold_set"], rec["config_name"], rec["parent"] or "", f"{rec['n_runs']} ({rec['n_ok']}/{rec['n_diverged']}/{rec['n_failed']})",
            ms("best_val_excess_return"), ms("final_val_excess_return"), ms("best_val_sharpe"),
            ms("final_val_sharpe"), ms("final_val_n_trades"), ms("final_sharpe_gap"),
            _delta(rec, "final_val_excess_return"), _delta(rec, "best_val_excess_return")]) + " |")
    return "\n".join(lines)


# --- CLI ---------------------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results/experiments.csv")
    p.add_argument("--agg-out", default="results/experiments_agg.csv")
    args = p.parse_args(argv)
    try:  # both tables are computed before anything is written
        summaries = read_summaries(args.runs)
        cols, rows = experiment_log(summaries)
        agg = aggregate(seed_runs(summaries))
    except MalformedSummaries as e:  # ConflictingSummaries too
        print(f"error: {e}\nnothing written.", file=sys.stderr)
        return 1
    write_csv(args.out, cols, rows)
    write_csv(args.agg_out, *agg_csv_rows(agg))
    print(markdown(agg))
    kinds = {k: sum(run_kind(s) == k for _, s in summaries) for k in ("seed", "ensemble", "final")}
    print(f"\nwrote {args.out} ({len(rows)} rows: " + ", ".join(f"{n} {k}" for k, n in kinds.items())
          + f") and {args.agg_out} ({len(agg)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
