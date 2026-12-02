"""W8 common-span comparison (results/hypotheses.md, W8 "Measurement amendment"). Val only, final weights.

    .venv/bin/python -m src.span_compare --root runs/wf3 --parent dqn_dueling_gamma0999 \\
        --children dqn_dueling_gamma0999_win24 dqn_dueling_gamma0999_win72 \\
        [--seeds 0 1 ... 14] [--out results/w8_common_span.md] [--csv results/w8_common_span.csv]

Why: with env.windows = N, gym-trading-env starts the episode at index N - 1 of the val split, so a
windowed child is scored on a shorter span than its parent (and market / always-flat move with it).
Every comparison A vs B (child vs parent, and win72 vs win24 for the dose response) is therefore made
on their COMMON span: per fold, span start = the later of the two configs' first scored timestamps
(row 0 of their val histories), and both histories are cut there (cut_history) and re-scored with
src.metrics.compute_metrics. Cutting a history at its own first timestamp is the identity, so a child
compared with its parent keeps its own (stored) numbers.

Histories (nothing is trained; the eval split is never built):
- single seeds: the run dir's val_history.pkl is the BEST checkpoint's episode, so the FINAL weights'
  val episode is replayed here: DQNAgent.load(model_final.pt) on make_env(config.yaml, "val");
- ensembles (vote, and mean_q if present; seed sets 0-4, 5-9, 10-14, 5-14): the ensemble dir's
  val_history.pkl (final weights), or, if it is missing (it is gitignored for fold runs), replayed
  with EnsembleAgent of the members' model_final.pt.
Every history is verified first: compute_metrics of the uncut history must equal the stored
final_val_* (single seed summary.json) / val_* (ensemble summary.json) exactly, else ValueError.

Cut convention (cut_history): keep the rows with date >= start (start must be one of the history's
dates), re-index from 0; the first kept row acts as the reset row. Consequences, by
compute_metrics' row-0 convention:
- returns, market return, Sharpe, max drawdown, time in market and action distribution are exactly
  those of the span (all ratios / diffs from the first kept row; drawdown peaks start there);
- n_trades counts position changes between consecutive kept rows. A cut history's row 0 holds the
  position the agent already had at the span start, so the trade INTO that position (made before
  the span) is not counted; a child's own row 0 is its real reset (flat), so its first entry is
  counted. The difference is at most 1 trade per episode (vs 500-900), and likewise the entry fee
  (0.01 %) is paid by the child but not by the cut parent. Not corrected, only documented.

Reported per comparison, exactly the W8 criteria (common span; uncut numbers as secondary):
1. single seeds: # (fold, seed) pairs where A's final val excess > B's (of the pairs present for
   both), and mean ± std (ddof=1) over folds x seeds of each;
2. vote ensembles s0-4, s5-9, s10-14, s5-14: fold-mean excess of A and B (only if all folds are
   present), and in how many of the 4 sets A is higher (mean_q the same, as secondary, if present);
3. mean final val n_trades of single seeds, A vs B;
Span length: "scored hours" = history rows (as in results/hypotheses.md: 1,393 / 1,441 / 1,441 for
win24 on wf3), steps = rows - 1. Warnings (stderr and a "Warnings" section): skipped single-seed runs
(missing, status diverged / failed, no model_final.pt), shown as "k of N pairs (M skipped)"; fewer
than all ensemble sets available for the vote criterion; ensemble sets with members outside --seeds.
4. dose response = the same table for win72 (A) vs win24 (B) on their common span;
plus market return and always-flat excess (= -market) per fold on each common span.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.agents.dqn import DQNAgent
from src.agents.ensemble import MODES, EnsembleAgent, ensemble_dir_name, seed_spec
from src.envs import make_env
from src.metrics import compute_metrics, run_episode
from src.train import check_no_eval_data, check_split_bounds
from src.utils import relax_warnings

ALL_SEEDS = tuple(range(15))
ENSEMBLE_SETS = ((0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (10, 11, 12, 13, 14), tuple(range(5, 15)))
SCORED = ("portfolio_return", "market_return", "excess_return", "sharpe", "max_drawdown", "n_trades",
          "time_in_market")


# --- cutting ---------------------------------------------------------------------------------

def cut_history(history: pd.DataFrame, start) -> pd.DataFrame:
    """Rows with date >= start, re-indexed from 0 (the first kept row acts as the reset row).
    start must be one of the history's dates (the spans of A and B share their hourly grid)."""
    start = pd.Timestamp(start)
    dates = pd.to_datetime(history["date"])
    if not (dates == start).any():
        raise ValueError(f"span start {start} is not a date of the history "
                         f"[{dates.iloc[0]} .. {dates.iloc[-1]}]")
    return history.loc[dates >= start].reset_index(drop=True)


def first_date(history: pd.DataFrame) -> pd.Timestamp:
    return pd.Timestamp(history["date"].iloc[0])


def span_metrics(history: pd.DataFrame, start) -> dict:
    return compute_metrics(cut_history(history, start))


def same_metrics(m: dict, stored: dict) -> bool:
    """compute_metrics output == the stored numbers (exactly; action_dist ignored, nulls = non-finite)."""
    for k in SCORED:
        a, b = m[k], stored.get(k)
        if b is None:
            if isinstance(a, float) and not math.isfinite(a):
                continue
            return False
        if a != b:
            return False
    return True


# --- histories -------------------------------------------------------------------------------

class Histories:
    """Final-weight val histories of one root, verified against the stored metrics; cached."""

    def __init__(self, root, verbose: bool = False):
        self.root, self.verbose = Path(root), verbose
        self._cache: dict[Path, pd.DataFrame | None] = {}
        self.skipped: dict[Path, str] = {}   # single-seed run dir -> why it has no final history
        self._envs: dict[str, object] = {}

    def _val_env(self, cfg: dict):
        key = json.dumps({k: cfg[k] for k in ("data", "env")}, sort_keys=True, default=str)
        if key not in self._envs:
            torch.set_num_threads(1)
            env = make_env(cfg, "val")
            relax_warnings()
            check_no_eval_data({"val": env})
            check_split_bounds({"val": env}, cfg)
            self._envs[key] = env
        return self._envs[key]

    def single(self, fold: int, config: str, seed: int) -> pd.DataFrame | None:
        """Final weights' val history of root/fold<k>/<config>/seed<s>, or None if the run is not ok."""
        d = self.root / f"fold{fold}" / config / f"seed{seed}"
        if d in self._cache:
            return self._cache[d]
        hist = None
        try:
            summary = json.loads((d / "summary.json").read_text())
        except (OSError, ValueError):
            summary = None
        if summary is None:
            self.skipped[d] = "missing (no readable summary.json)"
        elif summary.get("status") != "ok":
            self.skipped[d] = f"status {summary.get('status')!r}"
        elif not (d / "model_final.pt").exists():
            self.skipped[d] = "no model_final.pt"
        else:
            cfg = yaml.safe_load((d / "config.yaml").read_text())
            hist = run_episode(DQNAgent.load(d / "model_final.pt"), self._val_env(cfg))
            stored = {k: summary.get(f"final_val_{k}") for k in SCORED}
            if not same_metrics(compute_metrics(hist), stored):
                raise ValueError(f"{d}: replayed final-weight val episode does not reproduce summary.json final_val_*")
        self._cache[d] = hist
        return hist

    def ensemble(self, fold: int, config: str, seeds, mode: str) -> pd.DataFrame | None:
        """Final-weight ensemble val history (stored or replayed), or None if no summary.json."""
        d = self.root / f"fold{fold}" / config / ensemble_dir_name("final", mode, seeds)
        if d in self._cache:
            return self._cache[d]
        hist = None
        try:
            summary = json.loads((d / "summary.json").read_text())
        except (OSError, ValueError):
            summary = None
        if summary is not None and summary.get("status") == "ok":
            if sorted(summary.get("members", [])) != sorted(seeds) or summary.get("mode", mode) != mode:
                raise ValueError(f"{d}: summary.json members / mode do not match {seed_spec(seeds)} {mode}")
            if (d / "val_history.pkl").exists():
                hist = pd.read_pickle(d / "val_history.pkl")
            else:
                runs = [self.root / f"fold{fold}" / config / f"seed{s}" for s in sorted(seeds)]
                cfg = yaml.safe_load((runs[0] / "config.yaml").read_text())
                agent = EnsembleAgent.from_paths([r / "model_final.pt" for r in runs], mode=mode)
                hist = run_episode(agent, self._val_env(cfg))
            stored = {k: summary.get(f"val_{k}") for k in SCORED}
            if not same_metrics(compute_metrics(hist), stored):
                raise ValueError(f"{d}: val history does not reproduce summary.json val_*")
        self._cache[d] = hist
        return hist


def folds_of(root: Path) -> list[int]:
    return sorted(int(d.name[4:]) for d in Path(root).iterdir() if d.is_dir() and d.name[:4] == "fold"
                  and d.name[4:].isdigit())


def config_start(h: Histories, fold: int, config: str, seeds) -> pd.Timestamp | None:
    """First scored timestamp of a config in a fold (row 0 of its val histories; all must agree)."""
    starts = {first_date(x) for s in seeds if (x := h.single(fold, config, s)) is not None}
    if len(starts) > 1:
        raise ValueError(f"fold{fold}/{config}: seeds start at different timestamps {sorted(starts)}")
    return starts.pop() if starts else None


# --- comparison ------------------------------------------------------------------------------

def compare(h: Histories, a: str, b: str, seeds=ALL_SEEDS, folds=None, sets=ENSEMBLE_SETS) -> dict:
    """Common-span (and uncut) tables for A vs B. Returns {"spans", "singles", "ensembles"}:
    spans:      one row per fold: span_start, A/B first timestamps, market, always_flat (common span)
    singles:    one row per (fold, seed, config, cut) with the metrics (cut = "common" | "uncut")
    ensembles:  one row per (fold, set, mode, config, cut) with the metrics"""
    folds = folds_of(h.root) if folds is None else folds
    spans, singles, ens, warnings = [], [], [], []
    for k in folds:
        sa, sb = config_start(h, k, a, seeds), config_start(h, k, b, seeds)
        for cfg_name in (a, b):
            for s in seeds:
                d = h.root / f"fold{k}" / cfg_name / f"seed{s}"
                if d in h.skipped:
                    warnings.append(f"skipped run {d}: {h.skipped[d]}")
        if sa is None or sb is None:
            spans.append({"fold": k, "start_a": sa, "start_b": sb, "span_start": None})
            continue
        start = max(sa, sb)
        row = {"fold": k, "start_a": sa, "start_b": sb, "span_start": start}
        for cfg_name in (a, b):
            for s in seeds:
                hist = h.single(k, cfg_name, s)
                if hist is None:
                    continue
                for cut, m in (("common", span_metrics(hist, start)), ("uncut", compute_metrics(hist))):
                    singles.append({"fold": k, "seed": s, "config": cfg_name, "cut": cut,
                                    **{x: m[x] for x in SCORED}})
                if "market" not in row:
                    m = span_metrics(hist, start)
                    rows = len(cut_history(hist, start))
                    # scored hours = history rows (as in results/hypotheses.md); steps = rows - 1
                    row.update(market=m["market_return"], always_flat=-m["market_return"],
                               scored_hours=rows, steps=rows - 1)
            for mode in MODES:
                for st in sets:
                    hist = h.ensemble(k, cfg_name, st, mode)
                    if hist is None:
                        continue
                    for cut, m in (("common", span_metrics(hist, start)), ("uncut", compute_metrics(hist))):
                        ens.append({"fold": k, "set": seed_spec(st), "mode": mode, "config": cfg_name,
                                    "cut": cut, **{x: m[x] for x in SCORED}})
        spans.append(row)
    sets = tuple(tuple(int(x) for x in st) for st in sets)
    for st in sets:
        if not set(st) <= set(seeds):
            warnings.append(f"ensemble set s{seed_spec(st)} has members outside --seeds "
                            f"({seed_spec(sorted(set(st) - set(seeds)))}): its ensemble is still used, but those "
                            f"members' single-seed results are not in criterion 1")
    res = {"a": a, "b": b, "spans": pd.DataFrame(spans), "singles": pd.DataFrame(singles),
           "ensembles": pd.DataFrame(ens), "sets": sets, "folds": list(folds), "seeds": list(seeds)}
    for cut in ("common", "uncut"):
        v = criteria(res, cut)["ensembles"]["vote"]
        if v["n"] < len(sets):
            missing = [f"s{r['set']}" for r in v["rows"] if r["a_higher"] is None]
            warnings.append(f"{a} vs {b} ({cut}): vote criterion uses only {v['n']} of {len(sets)} ensemble sets; "
                            f"missing in some fold for A or B: {', '.join(missing)}")
    res["warnings"] = warnings
    return res


def criteria(res: dict, cut: str = "common") -> dict:
    """W8 criteria 1-3 for A vs B on one cut."""
    a, b = res["a"], res["b"]
    out: dict = {"cut": cut}
    s = res["singles"]
    if len(s):
        s = s[s["cut"] == cut]
        p = s.pivot_table(index=["fold", "seed"], columns="config", values="excess_return", aggfunc="first")
        p = p.dropna(subset=[c for c in (a, b) if c in p.columns]) if {a, b} <= set(p.columns) else p.iloc[0:0]
        out["pairs"] = len(p)
        out["a_wins"] = int((p[a] > p[b]).sum()) if len(p) else 0
        for c, key in ((a, "a"), (b, "b")):
            v = p[c] if len(p) else pd.Series(dtype=float)
            out[f"{key}_mean"] = float(v.mean()) if len(v) else math.nan
            out[f"{key}_std"] = float(v.std(ddof=1)) if len(v) > 1 else math.nan
            t = s[(s["config"] == c)].set_index(["fold", "seed"]).loc[p.index, "n_trades"] if len(p) else []
            out[f"{key}_trades"] = float(np.mean(t)) if len(t) else math.nan
    else:
        out.update(pairs=0, a_wins=0)
    out["pairs_expected"] = len(res.get("folds", [])) * len(res.get("seeds", []))
    out["pairs_skipped"] = out["pairs_expected"] - out["pairs"]
    e = res["ensembles"]
    folds = [int(f) for f in res["spans"]["fold"]] if len(res["spans"]) else []
    out["ensembles"] = {}
    for mode in MODES:
        rows, wins, n = [], 0, 0
        for st in res.get("sets", ENSEMBLE_SETS):
            spec = seed_spec(st)
            vals = {}
            for c in (a, b):
                sub = e[(e["cut"] == cut) & (e["mode"] == mode) & (e["set"] == spec) & (e["config"] == c)] \
                    if len(e) else e
                byf = dict(zip(sub["fold"], sub["excess_return"])) if len(sub) else {}
                vals[c] = float(np.mean([byf[f] for f in folds])) if folds and all(f in byf for f in folds) \
                    else math.nan
            higher = None
            if not (math.isnan(vals[a]) or math.isnan(vals[b])):
                higher = vals[a] > vals[b]
                n += 1
                wins += int(higher)
            rows.append({"set": spec, "a": vals[a], "b": vals[b], "a_higher": higher})
        out["ensembles"][mode] = {"rows": rows, "a_higher": wins, "n": n}
    return out


# --- report ----------------------------------------------------------------------------------

def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:+.1f}%"


def _num(x, fmt="{:.0f}") -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)


def section(res: dict, title: str) -> list[str]:
    a, b = res["a"], res["b"]
    lines = [f"## {title}: `{a}` (A) vs `{b}` (B)", "",
             "| Fold | A starts | B starts | Common span start | Scored hours (= history rows) | Steps (rows − 1) "
             "| Market | Always-flat excess |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in res["spans"].iterrows():
        lines.append(f"| {r['fold']} | {r['start_a']} | {r['start_b']} | {r['span_start']} | "
                     f"{_num(r.get('scored_hours'), '{:,.0f}')} | {_num(r.get('steps'), '{:,.0f}')} | "
                     f"{_pct(r.get('market'))} | {_pct(r.get('always_flat'))} |")
    lines.append("")
    for cut, label in (("common", "common span (primary)"), ("uncut", "uncut, each on its own span (secondary)")):
        c = criteria(res, cut)
        lines += [f"### {label.capitalize()}", "",
                  f"1. Single seeds: A > B in **{c['a_wins']}/{c['pairs']}** (fold, seed) pairs "
                  f"({c['pairs']} of {c['pairs_expected']} pairs, {c['pairs_skipped']} skipped: a run of A or B "
                  f"missing / not ok); "
                  f"final val excess mean ± std over folds × seeds: A {_pct(c.get('a_mean'))} ± {_pct(c.get('a_std'))}, "
                  f"B {_pct(c.get('b_mean'))} ± {_pct(c.get('b_std'))}.",
                  f"2. Vote ensembles, fold-mean excess: A higher in **{c['ensembles']['vote']['a_higher']}** of "
                  f"{c['ensembles']['vote']['n']} available of {len(res['sets'])} sets.",
                  f"3. Mean final val n_trades (single seeds): A {_num(c.get('a_trades'), '{:.1f}')}, "
                  f"B {_num(c.get('b_trades'), '{:.1f}')}.", "",
                  "| Mode | Seed set | A fold-mean excess | B fold-mean excess | A higher |", "|---|---|---|---|---|"]
        for mode in MODES:
            for r in c["ensembles"][mode]["rows"]:
                if math.isnan(r["a"]) and math.isnan(r["b"]):
                    continue
                lines.append(f"| {mode} | s{r['set']} | {_pct(r['a'])} | {_pct(r['b'])} | "
                             f"{'n/a' if r['a_higher'] is None else ('yes' if r['a_higher'] else 'no')} |")
        lines.append("")
    if res.get("warnings"):
        lines += ["### Warnings", ""] + [f"- {w}" for w in res["warnings"]] + [""]
    return lines


def build(root, parent: str, children, seeds=ALL_SEEDS, verbose: bool = False, sets=ENSEMBLE_SETS):
    h = Histories(root, verbose=verbose)
    results = [(f"{child} vs parent", compare(h, child, parent, seeds, sets=sets)) for child in children]
    if len(children) == 2:
        hi, lo = children[1], children[0]
        results.append((f"Dose response ({hi} vs {lo})", compare(h, hi, lo, seeds, sets=sets)))
    lines = ["# W8 common-span comparison (val, final weights)", "",
             "Generated by `python -m src.span_compare` (see its docstring for the cut convention: "
             "n_trades of a cut history does not count the trade into the position held at the span start, "
             "at most 1 per episode).", ""]
    tidy = []
    for title, res in results:
        lines += section(res, title)
        for kind in ("singles", "ensembles"):
            df = res[kind].copy()
            if len(df):
                df.insert(0, "kind", kind[:-1])
                df.insert(0, "comparison", f"{res['a']} vs {res['b']}")
                tidy.append(df)
    csv = pd.concat(tidy, ignore_index=True) if tidy else pd.DataFrame()
    return "\n".join(lines), csv, results


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="W8 common-span comparison of windowed children vs their parent (val).")
    p.add_argument("--root", required=True, help="e.g. runs/wf3")
    p.add_argument("--parent", required=True)
    p.add_argument("--children", nargs="+", required=True, help="the dose response compares the 2nd vs the 1st")
    p.add_argument("--seeds", type=int, nargs="+", default=list(ALL_SEEDS))
    p.add_argument("--out", default=None, help="write the markdown here")
    p.add_argument("--csv", default=None, help="write the tidy CSV here")
    args = p.parse_args(argv)
    md, csv, results = build(args.root, args.parent, args.children, args.seeds)
    print(md)
    for _, r in results:
        for w in r.get("warnings", []):
            print(f"warning: {w}", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(md + "\n")
    if args.csv:
        csv.to_csv(args.csv, index=False)
    empty = [f"{r['a']} vs {r['b']}" for _, r in results if criteria(r)["pairs"] == 0]
    if empty:
        print(f"error: no (fold, seed) pairs with both configs ok for: {', '.join(empty)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
