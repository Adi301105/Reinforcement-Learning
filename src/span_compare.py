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
4. dose response = the same table for win72 (A) vs win24 (B) on their common span (only with exactly
   2 children; --no-dose-response skips it);
plus market return and always-flat excess (= -market) per fold on each common span.

W9 (results/hypotheses.md, "Regularisation reduces memorisation"), --report w9:

    .venv/bin/python -m src.span_compare --report w9 --root runs/wf3 --parent dqn_dueling_gamma0999 \\
        --children dqn_dueling_gamma0999_hid32x32 dqn_dueling_gamma0999_hid64 dqn_dueling_gamma0999_wd1e-4 \\
        dqn_dueling_gamma0999_drop02 dqn_dueling_gamma0999_steps150k \\
        [--out results/w9_regularisation.md] [--csv results/w9_regularisation.csv]

Same replay + verification, no dose response. All W9 configs score the same val span, so every fold
must have A start == B start (else ValueError) and the cut is the identity: only one table is shown
(the "uncut" one would repeat it). Per child vs parent, the W9 criteria:
1. memorisation: mean ± std over the (fold, seed) pairs of the final train − val Sharpe gap
   (summary.json final_train_sharpe − final_val_sharpe; final_val_sharpe is the replayed, verified
   one) and mean final train Sharpe, A vs B; holds if A's mean gap < B's;
2. single seeds: holds if A > B in at least 23 of the 45 pairs (a strict majority: pairs // 2 + 1)
   and A's mean final val excess > B's;
3. vote ensembles: holds if A's fold-mean excess is higher in at least 3 of the 4 seed sets
   (mean_q shown as secondary);
mean final val n_trades (reported, not a criterion), and a verdict: supported (1, 2, 3), memorisation
only (1, but not 2 or 3), rejected (otherwise). The verdict needs every expected pair and every
vote set; with any missing it reads "undecided (incomplete)".

W10 (results/hypotheses.md, "Compact multi-horizon features"), --report w10 with explicit comparisons,
each child against its OWN parent:

    .venv/bin/python -m src.span_compare --report w10 --root runs/wf3 --pairs \\
        dqn_dueling_gamma0999_clip5:dqn_dueling_gamma0999 \\
        dqn_dueling_gamma0999_clip5_rv:dqn_dueling_gamma0999_clip5 \\
        dqn_dueling_gamma0999_clip5_tech:dqn_dueling_gamma0999_clip5 \\
        dqn_dueling_gamma0999_clip5_time:dqn_dueling_gamma0999_clip5 \\
        dqn_dueling_gamma0999_clip5_drop02:dqn_dueling_gamma0999_clip5 \\
        dqn_dueling_gamma0999_clip5_drop02_rv:dqn_dueling_gamma0999_clip5_drop02 \\
        dqn_dueling_gamma0999_clip5_drop02_tech:dqn_dueling_gamma0999_clip5_drop02 \\
        dqn_dueling_gamma0999_clip5_drop02_time:dqn_dueling_gamma0999_clip5_drop02 \\
        [--out results/w10_features.md] [--csv results/w10_features.csv]

Same replay + verification and the W9 equal-span check per comparison; in addition every compared config
must be scored on the same val span (start and scored hours) in each fold, else ValueError. The feature
set of each config is read from its resolved run configs (data.feature_set, absent = default); a
comparison whose child and parent have the same feature set is a CONTROL (reported with the same
verdict, excluded from the W10 verdict). Per comparison (w10_verdict):
1. single seeds: A wins >= pairs // 2 + 1 (23 of 45) pairs and A's mean final val excess > B's;
2. vote ensembles: A's fold-mean excess higher in >= 3 of the 4 seed sets;
better (1 and 2), worse (B satisfies 1 and 2 against A), inconclusive otherwise; ties count for neither
side; "undecided (incomplete)" unless every pair and vote set is present. Reported, not criteria: the
train − val Sharpe gap and final train Sharpe (mean ± std), mean trades, mean_q ensembles; per fold the
single-seed mean ± std excess of A and B, the vote ensembles per seed set, market and always-flat.
Per feature set (the child's): supported if better in >= 1 of its comparisons and worse in none (an
undecided comparison without a worse one makes it undecided); W10 overall: supported if >= 1 feature
set is supported. Candidacy bar (reported): in how many vote sets each feature-set child's fold-mean
excess beats always-flat's fold-mean excess (needs >= 3 of 4). The CSV keeps only the (identical)
common cut and adds role (child / parent), feature_set and control.

W11 (results/hypotheses.md, "The training reward ..."), --report w11 with explicit comparisons:

    .venv/bin/python -m src.span_compare --report w11 --root runs/wf3 --pairs \\
        dqn_dueling_gamma0999_rexcess:dqn_dueling_gamma0999 \\
        dqn_dueling_gamma0999_rtrade:dqn_dueling_gamma0999 \\
        dqn_dueling_gamma0999_rdd:dqn_dueling_gamma0999 \\
        [--out results/w11_rewards.md] [--csv results/w11_rewards.csv]

The W10 machinery with env.reward as the compared factor instead of data.feature_set (FACTORS; the
reward is read from the resolved run configs, and must be present). Same checks, per-comparison criteria,
verdict (w10_verdict), per-fold tables and controls (child reward == parent reward). Per reward (the
child's): supported if its comparison is better (factor_verdicts; with one comparison per reward this is
the W10 rule); W11 overall: supported if >= 1 reward is supported. Candidacy bar (strict): candidate =
the comparison is better AND the vote fold-mean excess beats always-flat's fold-mean excess in >= 3 of
the 4 seed sets. Reported, not criteria, per comparison (A vs B, mean over the same folds x seeds as
criterion 1, single seeds' final weights, val): the share of val hours short (sum of the action_dist
shares of the negative positions, i.e. "-1"; the replayed action_dist is checked against summary.json
final_val_action_dist), final val n_trades and final val max drawdown. The CSV is W10's with reward in
place of feature_set and an extra short_share column.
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
REPORTS = ("w8", "w9", "w10", "w11")
# W10 / W11: the factor compared by each child-vs-parent pair, read from the resolved run configs
# (key, value if absent (None: must be present), name in the report, CSV column)
FACTORS = {"w10": {"key": ("data", "feature_set"), "default": "default", "name": "feature set",
                   "column": "feature_set"},
           "w11": {"key": ("env", "reward"), "default": None, "name": "reward", "column": "reward"}}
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
        self.summaries: dict[Path, dict] = {}  # single-seed run dir -> its summary.json (runs with a history)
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
            self.summaries[d] = summary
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

def short_share(action_dist: dict) -> float:
    """Share of steps at a short position: sum of the action_dist shares of negative positions
    (keys as src.metrics.position_key, e.g. "-1")."""
    return float(sum(v for k, v in action_dist.items() if float(k) < 0))


def compare(h: Histories, a: str, b: str, seeds=ALL_SEEDS, folds=None, sets=ENSEMBLE_SETS,
            train_gap: bool = False, shorts: bool = False) -> dict:
    """Common-span (and uncut) tables for A vs B. Returns {"spans", "singles", "ensembles"}:
    spans:      one row per fold: span_start, A/B first timestamps, market, always_flat (common span)
    singles:    one row per (fold, seed, config, cut) with the metrics (cut = "common" | "uncut");
                with train_gap also final_train_sharpe and train_val_gap (= summary.json
                final_train_sharpe − final_val_sharpe, the same on both cuts: whole-span numbers);
                with shorts also short_share (single seeds: the uncut action_dist must equal summary.json
                final_val_action_dist, else ValueError)
    ensembles:  one row per (fold, set, mode, config, cut) with the metrics (and short_share)"""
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
                extra = {}
                if train_gap:
                    summ = h.summaries[h.root / f"fold{k}" / cfg_name / f"seed{s}"]
                    tr, va = summ.get("final_train_sharpe"), summ.get("final_val_sharpe")
                    extra = {"final_train_sharpe": math.nan if tr is None else float(tr),
                             "train_val_gap": math.nan if tr is None or va is None else float(tr) - float(va)}
                if shorts:
                    d = h.root / f"fold{k}" / cfg_name / f"seed{s}"
                    if compute_metrics(hist)["action_dist"] != h.summaries[d].get("final_val_action_dist"):
                        raise ValueError(f"{d}: replayed final-weight val action_dist does not reproduce "
                                         f"summary.json final_val_action_dist")
                for cut, m in (("common", span_metrics(hist, start)), ("uncut", compute_metrics(hist))):
                    sh = {"short_share": short_share(m["action_dist"])} if shorts else {}
                    singles.append({"fold": k, "seed": s, "config": cfg_name, "cut": cut,
                                    **{x: m[x] for x in SCORED}, **extra, **sh})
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
                        sh = {"short_share": short_share(m["action_dist"])} if shorts else {}
                        ens.append({"fold": k, "set": seed_spec(st), "mode": mode, "config": cfg_name,
                                    "cut": cut, **{x: m[x] for x in SCORED}, **sh})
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
        out["b_wins"] = int((p[b] > p[a]).sum()) if len(p) else 0   # ties count for neither side
        for c, key in ((a, "a"), (b, "b")):
            v = p[c] if len(p) else pd.Series(dtype=float)
            out[f"{key}_mean"] = float(v.mean()) if len(v) else math.nan
            out[f"{key}_std"] = float(v.std(ddof=1)) if len(v) > 1 else math.nan
            t = s[(s["config"] == c)].set_index(["fold", "seed"]).loc[p.index, "n_trades"] if len(p) else []
            out[f"{key}_trades"] = float(np.mean(t)) if len(t) else math.nan
            if "train_val_gap" in s.columns:  # W9: over the same pairs
                own = s[(s["config"] == c)].set_index(["fold", "seed"])
                g = own.loc[p.index, "train_val_gap"] if len(p) else pd.Series(dtype=float)
                tr = own.loc[p.index, "final_train_sharpe"] if len(p) else pd.Series(dtype=float)
                # any missing final_train_sharpe -> NaN (criterion 1 then undecided, not a silent partial mean)
                out[f"{key}_gap"] = float(g.mean()) if len(g) and not g.isna().any() else math.nan
                out[f"{key}_gap_std"] = float(g.std(ddof=1)) if len(g) > 1 else math.nan
                out[f"{key}_train_sharpe"] = float(tr.mean()) if len(tr) else math.nan
            if "short_share" in s.columns:  # W11 (reported): over the same pairs
                own = s[(s["config"] == c)].set_index(["fold", "seed"])
                for col, name in (("short_share", "short"), ("max_drawdown", "mdd")):
                    x = own.loc[p.index, col] if len(p) else pd.Series(dtype=float)
                    out[f"{key}_{name}"] = float(x.mean()) if len(x) else math.nan
    else:
        out.update(pairs=0, a_wins=0, b_wins=0)
    out["pairs_expected"] = len(res.get("folds", [])) * len(res.get("seeds", []))
    out["pairs_skipped"] = out["pairs_expected"] - out["pairs"]
    e = res["ensembles"]
    folds = [int(f) for f in res["spans"]["fold"]] if len(res["spans"]) else []
    out["ensembles"] = {}
    for mode in MODES:
        rows, wins, b_wins, n = [], 0, 0, 0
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
                b_wins += int(vals[b] > vals[a])
            rows.append({"set": spec, "a": vals[a], "b": vals[b], "a_higher": higher})
        out["ensembles"][mode] = {"rows": rows, "a_higher": wins, "b_higher": b_wins, "n": n}
    return out


def w9_verdict(c: dict, n_sets: int) -> dict:
    """W9 rule (results/hypotheses.md) for A (child) vs B (parent) from criteria(res) with train_gap:
    c1 A's mean gap < B's; c2 A wins >= pairs // 2 + 1 (23 of 45) and A's mean excess > B's;
    c3 vote: A higher in >= n_sets // 2 + 1 sets (3 of 4). Verdict only if every expected pair and
    every vote set is present, else "undecided (incomplete)"."""
    vote = c["ensembles"]["vote"]
    complete = (c["pairs"] == c["pairs_expected"] and c["pairs"] > 0 and vote["n"] == n_sets
                and math.isfinite(c.get("a_gap", math.nan)) and math.isfinite(c.get("b_gap", math.nan)))
    need_wins = c["pairs"] // 2 + 1
    need_sets = n_sets // 2 + 1
    c1 = bool(c.get("a_gap", math.nan) < c.get("b_gap", math.nan))
    c2 = bool(c["a_wins"] >= need_wins and c.get("a_mean", math.nan) > c.get("b_mean", math.nan))
    c3 = bool(vote["a_higher"] >= need_sets)
    if not complete:
        verdict = "undecided (incomplete)"
    elif c1 and c2 and c3:
        verdict = "supported"
    elif c1:
        verdict = "memorisation only"
    else:
        verdict = "rejected"
    return {"c1": c1, "c2": c2, "c3": c3, "need_wins": need_wins, "need_sets": need_sets,
            "complete": complete, "verdict": verdict}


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


def _yes(x: bool) -> str:
    return "holds" if x else "fails"


def section_w9(res: dict, title: str) -> list[str]:
    """W9 section: one table (the spans are equal, the cut is the identity) with criteria 1-3, trades
    and the verdict."""
    a, b = res["a"], res["b"]
    lines = [f"## {title}: `{a}` (A) vs `{b}` (B)", "",
             "Both configs are scored on the same val span in every fold (checked), so nothing is cut.", "",
             "| Fold | Val span start | Scored hours (= history rows) | Steps (rows − 1) | Market | Always-flat excess |",
             "|---|---|---|---|---|---|"]
    for _, r in res["spans"].iterrows():
        lines.append(f"| {r['fold']} | {r['span_start']} | {_num(r.get('scored_hours'), '{:,.0f}')} | "
                     f"{_num(r.get('steps'), '{:,.0f}')} | {_pct(r.get('market'))} | {_pct(r.get('always_flat'))} |")
    c = criteria(res, "common")
    v = w9_verdict(c, len(res["sets"]))
    vote = c["ensembles"]["vote"]
    lines += ["",
              f"1. Memorisation ({_yes(v['c1'])}: A's mean gap < B's): final train − val Sharpe gap, mean ± std over "
              f"folds × seeds: A {_num(c.get('a_gap'), '{:.2f}')} ± {_num(c.get('a_gap_std'), '{:.2f}')}, "
              f"B {_num(c.get('b_gap'), '{:.2f}')} ± {_num(c.get('b_gap_std'), '{:.2f}')}; "
              f"mean final train Sharpe: A {_num(c.get('a_train_sharpe'), '{:.2f}')}, "
              f"B {_num(c.get('b_train_sharpe'), '{:.2f}')}.",
              f"2. Single seeds ({_yes(v['c2'])}: A > B in ≥ {v['need_wins']} pairs and a higher mean): "
              f"A > B in **{c['a_wins']}/{c['pairs']}** (fold, seed) pairs "
              f"({c['pairs']} of {c['pairs_expected']} pairs, {c['pairs_skipped']} skipped: a run of A or B "
              f"missing / not ok); final val excess mean ± std over folds × seeds: "
              f"A {_pct(c.get('a_mean'))} ± {_pct(c.get('a_std'))}, B {_pct(c.get('b_mean'))} ± {_pct(c.get('b_std'))}.",
              f"3. Vote ensembles ({_yes(v['c3'])}: A higher in ≥ {v['need_sets']} of {len(res['sets'])} sets): "
              f"fold-mean excess, A higher in **{vote['a_higher']}** of {vote['n']} available of "
              f"{len(res['sets'])} sets.",
              f"- Mean final val n_trades (single seeds, not a criterion): A {_num(c.get('a_trades'), '{:.1f}')}, "
              f"B {_num(c.get('b_trades'), '{:.1f}')}.",
              f"- **Verdict: {v['verdict']}**" + ("" if v["complete"] else
                                                  " (a verdict needs every (fold, seed) pair and every vote set)"),
              "", "| Mode | Seed set | A fold-mean excess | B fold-mean excess | A higher |", "|---|---|---|---|---|"]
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


def check_equal_spans(res: dict, report: str = "W9") -> None:
    """W9 / W10: every fold's A and B start at the same timestamp (no windows), so no cut is needed."""
    for _, r in res["spans"].iterrows():
        if r["start_a"] is not None and r["start_b"] is not None and r["start_a"] != r["start_b"]:
            raise ValueError(f"fold{r['fold']}: {res['a']} starts at {r['start_a']}, {res['b']} at {r['start_b']}; "
                             f"the {report} report assumes equal val spans (use the W8 report)")


# --- W10 ------------------------------------------------------------------------------------

def w10_verdict(c: dict, n_sets: int) -> dict:
    """W10 rule (results/hypotheses.md) for A (child) vs B (its own parent) from criteria(res):
    child c1: A wins >= pairs // 2 + 1 (23 of 45) pairs and A's mean excess > B's; c2: A's vote fold-mean
    excess higher in >= n_sets // 2 + 1 (3 of 4) sets. p1 / p2: the same for B against A. Ties count for
    neither side. better (c1 and c2), worse (p1 and p2), inconclusive otherwise; "undecided (incomplete)"
    unless every expected pair and every vote set is present. The gap / trades are not criteria."""
    vote = c["ensembles"]["vote"]
    complete = c["pairs"] == c["pairs_expected"] and c["pairs"] > 0 and vote["n"] == n_sets
    need_wins = c["pairs"] // 2 + 1
    need_sets = n_sets // 2 + 1
    a_mean, b_mean = c.get("a_mean", math.nan), c.get("b_mean", math.nan)
    c1 = bool(c["a_wins"] >= need_wins and a_mean > b_mean)
    c2 = bool(vote["a_higher"] >= need_sets)
    p1 = bool(c["b_wins"] >= need_wins and b_mean > a_mean)
    p2 = bool(vote["b_higher"] >= need_sets)
    if not complete:
        verdict = "undecided (incomplete)"
    elif c1 and c2:
        verdict = "better"
    elif p1 and p2:
        verdict = "worse"
    else:
        verdict = "inconclusive"
    return {"c1": c1, "c2": c2, "p1": p1, "p2": p2, "need_wins": need_wins, "need_sets": need_sets,
            "complete": complete, "verdict": verdict}


def config_factor(root, config: str, folds, seeds, key=("data", "feature_set"), default="default") -> str:
    """The compared factor (W10: data.feature_set, absent = "default"; W11: env.reward, must be present) of a
    config's resolved run configs (root/fold<k>/<config>/seed<s>/config.yaml); all present runs must agree,
    and at least one must exist."""
    found = set()
    for k in folds:
        for s in seeds:
            f = Path(root) / f"fold{k}" / config / f"seed{s}" / "config.yaml"
            if f.exists():
                found.add((yaml.safe_load(f.read_text()).get(key[0]) or {}).get(key[1], default))
    if len(found) != 1 or None in found:
        raise ValueError(f"{config}: expected one {'.'.join(key)} in its run configs under {root}, found "
                         f"{sorted(map(str, found)) if found else 'no config.yaml'}")
    return found.pop()


def config_feature_set(root, config: str, folds, seeds) -> str:
    """data.feature_set of a config's resolved run configs (absent = "default"); see config_factor."""
    return config_factor(root, config, folds, seeds, FACTORS["w10"]["key"], FACTORS["w10"]["default"])


def is_control(comp: dict) -> bool:
    """A comparison is a control (not part of the W10 / W11 verdict) if child and parent have the same factor
    (W10: feature set, W11: reward)."""
    return comp["child_factor"] == comp["parent_factor"]


def factor_verdicts(comparisons) -> dict:
    """comparisons: [{"child", "parent", "child_factor", "parent_factor", "verdict"}, ...]. Controls are
    skipped; the others are grouped by the child's factor (W10: feature set, W11: reward): supported if better
    in >= 1 of its comparisons and worse in none; not supported if worse in any, or never better; undecided
    (incomplete) if no comparison is worse but one is undecided (it could still turn out worse, or be the only
    better one). With one comparison per factor (W11) this is: supported iff better.
    Returns {factor: {"comparisons": [...], "verdict": ...}} in first-seen order."""
    out: dict = {}
    for comp in comparisons:
        if not is_control(comp):
            out.setdefault(comp["child_factor"], {"comparisons": []})["comparisons"].append(comp)
    for d in out.values():
        vs = [c["verdict"] for c in d["comparisons"]]
        if "worse" in vs:
            d["verdict"] = "not supported"
        elif any(v.startswith("undecided") for v in vs):
            d["verdict"] = "undecided (incomplete)"
        elif "better" in vs:
            d["verdict"] = "supported"
        else:
            d["verdict"] = "not supported"
    return out


w10_feature_set_verdicts = factor_verdicts


def w10_overall(fs_verdicts: dict) -> str:
    """W10 / W11 overall: supported if at least one feature set / reward is supported; undecided if none is
    but one is undecided."""
    vs = [d["verdict"] for d in fs_verdicts.values()]
    if "supported" in vs:
        return "supported"
    if any(v.startswith("undecided") for v in vs):
        return "undecided (incomplete)"
    return "not supported"


def flat_bar(res: dict, c: dict) -> dict:
    """Candidacy bar: in how many vote sets A's fold-mean excess > always-flat's fold-mean excess (strict;
    needs >= n_sets // 2 + 1 of all n_sets). Always-flat fold mean = mean over the folds' always-flat excess
    (NaN if a fold has none)."""
    sp = res["spans"]
    flat = sp["always_flat"].astype(float) if "always_flat" in sp.columns else pd.Series(dtype=float)
    flat_mean = float(flat.mean()) if len(flat) and not flat.isna().any() else math.nan
    n_sets = len(res["sets"])
    rows = c["ensembles"]["vote"]["rows"]
    avail = [r for r in rows if not (math.isnan(r["a"]) or math.isnan(flat_mean))]
    beats = sum(int(r["a"] > flat_mean) for r in avail)
    need = n_sets // 2 + 1
    return {"flat": flat_mean, "beats": beats, "n": len(avail), "need": need,
            "met": len(avail) == n_sets and beats >= need, "complete": len(avail) == n_sets}


def _kind(res: dict) -> str:
    if res["a_factor"] == res["b_factor"]:
        return f"control (both `{res['a_factor']}`)"
    return f"{res.get('factor_name', 'feature set')} `{res['a_factor']}` (parent `{res['b_factor']}`)"


def check_common_val_span(results, report: str = "W10") -> None:
    """W10 / W11: every compared config is scored on the same val span per fold (start and scored hours)."""
    per_fold: dict = {}
    for _, res in results:
        for _, r in res["spans"].iterrows():
            if pd.isna(r["span_start"]):
                continue
            per_fold.setdefault(int(r["fold"]), {}).setdefault((r["span_start"], r.get("scored_hours")), []) \
                .append(f"{res['a']} vs {res['b']}")
    for k, spans in per_fold.items():
        if len(spans) > 1:
            raise ValueError(f"fold{k}: the {report} comparisons are not all scored on the same val span "
                             f"(start, scored hours): {spans}")


def _pm(m, sd) -> str:
    return f"{_pct(m)} ± {_pct(sd)}"


def _share(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:.1f}%"


def section_w10(res: dict, title: str) -> list[str]:
    """W10 / W11 section: per-fold results, criteria 1-2 for the child and for the parent, the reported (not
    criteria) gap / train Sharpe / trades (W11 also short share / max drawdown), the verdict, the fold-mean
    ensembles and per-fold vote ensembles. res["report"] ("w10" if absent) names the verdict."""
    a, b = res["a"], res["b"]
    report = res.get("report", "w10").upper()
    c = criteria(res, "common")
    v = w10_verdict(c, len(res["sets"]))
    vote = c["ensembles"]["vote"]
    s = res["singles"]
    s = s[s["cut"] == "common"] if len(s) else s
    lines = [f"## `{a}` (A, child) vs `{b}` (B, parent)", "",   # title ("child vs parent") would repeat it
             f"Kind: {_kind(res)}" + (f" — not part of the {report} verdict." if res["a_factor"] == res["b_factor"]
                                      else "."),
             "Both configs are scored on the same val span in every fold (checked), so nothing is cut.", "",
             "| Fold | Val span start | Scored hours (= history rows) | Market | Always-flat excess "
             "| A single-seed excess mean ± std (n) | B single-seed excess mean ± std (n) |",
             "|---|---|---|---|---|---|---|"]
    for _, r in res["spans"].iterrows():
        cells = []
        for cfg_name in (a, b):
            x = s[(s["fold"] == r["fold"]) & (s["config"] == cfg_name)]["excess_return"] if len(s) else []
            cells.append(f"{_pm(float(np.mean(x)) if len(x) else math.nan, float(np.std(x, ddof=1)) if len(x) > 1 else math.nan)} "
                         f"({len(x)})")
        lines.append(f"| {r['fold']} | {r['span_start']} | {_num(r.get('scored_hours'), '{:,.0f}')} | "
                     f"{_pct(r.get('market'))} | {_pct(r.get('always_flat'))} | {cells[0]} | {cells[1]} |")
    ties = c["pairs"] - c["a_wins"] - c["b_wins"]
    lines += ["",
              f"1. Single seeds (child {_yes(v['c1'])}: A > B in ≥ {v['need_wins']} pairs and a higher mean): "
              f"A > B in **{c['a_wins']}/{c['pairs']}** (fold, seed) pairs, B > A in {c['b_wins']}, ties {ties} "
              f"({c['pairs']} of {c['pairs_expected']} pairs, {c['pairs_skipped']} skipped: a run of A or B "
              f"missing / not ok); final val excess mean ± std over folds × seeds: "
              f"A {_pm(c.get('a_mean'), c.get('a_std'))}, B {_pm(c.get('b_mean'), c.get('b_std'))}.",
              f"2. Vote ensembles (child {_yes(v['c2'])}: A higher in ≥ {v['need_sets']} of {len(res['sets'])} sets): "
              f"fold-mean excess, A higher in **{vote['a_higher']}**, B higher in {vote['b_higher']} of "
              f"{vote['n']} available of {len(res['sets'])} sets.",
              f"- Parent against the child: 1 {_yes(v['p1'])} (B > A in {c['b_wins']} pairs, needs "
              f"≥ {v['need_wins']}, and a higher mean), 2 {_yes(v['p2'])} (B higher in {vote['b_higher']} sets, "
              f"needs ≥ {v['need_sets']}).",
              f"- Reported, not criteria: final train − val Sharpe gap, mean ± std over folds × seeds: "
              f"A {_num(c.get('a_gap'), '{:.2f}')} ± {_num(c.get('a_gap_std'), '{:.2f}')}, "
              f"B {_num(c.get('b_gap'), '{:.2f}')} ± {_num(c.get('b_gap_std'), '{:.2f}')}; "
              f"mean final train Sharpe: A {_num(c.get('a_train_sharpe'), '{:.2f}')}, "
              f"B {_num(c.get('b_train_sharpe'), '{:.2f}')}; mean final val n_trades (single seeds): "
              f"A {_num(c.get('a_trades'), '{:.1f}')}, B {_num(c.get('b_trades'), '{:.1f}')}."]
    if "short_share" in s.columns:   # W11
        lines.append(f"- Reported, not criteria ({report}), mean over the same folds × seeds of the single seeds' "
                     f"final val: share of hours short (position < 0) A {_share(c.get('a_short'))}, "
                     f"B {_share(c.get('b_short'))}; n_trades A {_num(c.get('a_trades'), '{:.1f}')}, "
                     f"B {_num(c.get('b_trades'), '{:.1f}')}; max drawdown A {_share(c.get('a_mdd'))}, "
                     f"B {_share(c.get('b_mdd'))}.")
    lines += [f"- **Verdict: {v['verdict']}**" + ("" if v["complete"] else
                                                  " (a verdict needs every (fold, seed) pair and every vote set)"),
              "", "Fold-mean excess of the ensembles (mean_q is secondary):", "",
              "| Mode | Seed set | A fold-mean excess | B fold-mean excess | A higher |", "|---|---|---|---|---|"]
    for mode in MODES:
        for r in c["ensembles"][mode]["rows"]:
            if math.isnan(r["a"]) and math.isnan(r["b"]):
                continue
            lines.append(f"| {mode} | s{r['set']} | {_pct(r['a'])} | {_pct(r['b'])} | "
                         f"{'n/a' if r['a_higher'] is None else ('yes' if r['a_higher'] else 'no')} |")
    e = res["ensembles"]
    e = e[(e["cut"] == "common") & (e["mode"] == "vote")] if len(e) else e
    lines += ["", "Vote ensembles per fold (excess):", "",
              "| Seed set | Fold | A excess | B excess | Always-flat excess |", "|---|---|---|---|---|"]
    flat = dict(zip(res["spans"]["fold"], res["spans"].get("always_flat", [math.nan] * len(res["spans"]))))
    for st in res["sets"]:
        spec = seed_spec(st)
        for k in res["spans"]["fold"]:
            vals = []
            for cfg_name in (a, b):
                x = e[(e["set"] == spec) & (e["fold"] == k) & (e["config"] == cfg_name)]["excess_return"] \
                    if len(e) else []
                vals.append(float(x.iloc[0]) if len(x) else math.nan)
            lines.append(f"| s{spec} | {k} | {_pct(vals[0])} | {_pct(vals[1])} | {_pct(flat.get(k))} |")
    lines.append("")
    if res.get("warnings"):
        lines += ["### Warnings", ""] + [f"- {w}" for w in res["warnings"]] + [""]
    return lines


def _comparison_table(results) -> tuple[list[str], list[dict]]:
    """W10 / W11 summary table (one row per comparison) and the comparisons
    [{"child", "parent", "child_factor", "parent_factor", "verdict", "res", "c"}, ...]."""
    lines = ["| Child (A) | Parent (B) | Kind | 1. single seeds A > B (B > A); mean A vs B "
             "| 2. vote sets A higher (B higher) | Gap A vs B (reported) | Verdict |",
             "|---|---|---|---|---|---|---|"]
    comps = []
    for _, res in results:
        c = criteria(res, "common")
        v = w10_verdict(c, len(res["sets"]))
        vote = c["ensembles"]["vote"]
        comps.append({"child": res["a"], "parent": res["b"], "child_factor": res["a_factor"],
                      "parent_factor": res["b_factor"], "verdict": v["verdict"], "res": res, "c": c})
        lines.append(f"| `{res['a']}` | `{res['b']}` | {_kind(res)} | {c['a_wins']}/{c['pairs']} ({c['b_wins']}); "
                     f"{_pct(c.get('a_mean'))} vs {_pct(c.get('b_mean'))} | {vote['a_higher']}/{vote['n']} "
                     f"({vote['b_higher']}) | {_num(c.get('a_gap'), '{:.2f}')} vs {_num(c.get('b_gap'), '{:.2f}')} "
                     f"| {v['verdict']} |")
    return lines, comps


def w11_candidate(comp: dict) -> dict:
    """W11 candidacy (strict): the comparison is better AND its vote ensembles clear the always-flat bar
    (flat_bar: fold-mean excess > always-flat's in >= 3 of the 4 seed sets). Controls are never candidates."""
    bar = flat_bar(comp["res"], comp["c"])
    return {**bar, "candidate": (not is_control(comp)) and comp["verdict"] == "better" and bar["met"]}


def w11_summary(results) -> list[str]:
    """W11 summary: the comparison table, per-reward and overall verdicts, the candidacy bar, and the
    reported (not criteria) short share / trades / max drawdown per comparison."""
    lines = ["# W11 training reward (val, final weights)", "",
             "Generated by `python -m src.span_compare --report w11` (see its docstring). Every child is "
             "compared with its own parent on the same folds, seeds and val span. A comparison whose child "
             "and parent use the same env.reward is a control, reported but not part of the W11 verdict.", ""]
    table, comps = _comparison_table(results)
    lines += table
    rv = factor_verdicts(comps)
    overall = w10_overall(rv)
    lines += ["", "Per reward (supported if its comparison is better):", "",
              "| Reward | Comparison (child vs parent: verdict) | Verdict |", "|---|---|---|"]
    for r, d in rv.items():
        lines.append(f"| `{r}` | " + "; ".join(f"`{x['child']}` vs `{x['parent']}`: {x['verdict']}"
                                               for x in d["comparisons"]) + f" | {d['verdict']} |")
    supported = [r for r, d in rv.items() if d["verdict"] == "supported"]
    lines += ["", f"W11 overall (supported if at least one reward is supported): **{overall}**"
                  + (f" ({', '.join(supported)})" if supported else "") + ".", ""]
    odd = [r for r, d in rv.items() if len(d["comparisons"]) != 1]
    if odd:
        lines += [f"Note: W11 expects 1 comparison per reward; {', '.join(f'`{x}`' for x in odd)} "
                  f"{'has' if len(odd) == 1 else 'have'} several here (then: supported if better in at least one "
                  f"and worse in none).", ""]
    lines += ["Candidacy bar (not a W11 criterion; needed to be named a confirmation candidate): vote "
              "fold-mean excess > always-flat's fold-mean excess in at least 3 of the 4 seed sets. Candidate = "
              "this comparison is better and the bar is met.", "",
              "| Child | Reward | Comparison verdict | Always-flat fold mean | Vote sets beating always-flat | Bar "
              "| Candidate |", "|---|---|---|---|---|---|---|"]
    for comp in comps:
        if is_control(comp):
            continue
        bar = w11_candidate(comp)
        lines.append(f"| `{comp['child']}` | `{comp['child_factor']}` | {comp['verdict']} | {_pct(bar['flat'])} | "
                     f"{bar['beats']}/{bar['n']} of {len(comp['res']['sets'])} | "
                     f"{'met' if bar['met'] else ('not met' if bar['complete'] else 'incomplete')} | "
                     f"{'yes' if bar['candidate'] else 'no'} |")
    lines += ["", "Reported, not criteria: mean over the same folds × seeds as criterion 1 of the single seeds' "
                  "final val share of hours short (position < 0), n_trades and max drawdown.", "",
              "| Child (A) | Parent (B) | Share short A vs B | Trades A vs B | Max drawdown A vs B |",
              "|---|---|---|---|---|"]
    for comp in comps:
        c = comp["c"]
        lines.append(f"| `{comp['child']}` | `{comp['parent']}` | {_share(c.get('a_short'))} vs "
                     f"{_share(c.get('b_short'))} | {_num(c.get('a_trades'), '{:.1f}')} vs "
                     f"{_num(c.get('b_trades'), '{:.1f}')} | {_share(c.get('a_mdd'))} vs {_share(c.get('b_mdd'))} |")
    lines.append("")
    return lines


def w10_summary(results) -> list[str]:
    """W10 summary: one row per comparison, the per-feature-set verdicts, the overall verdict and the
    candidacy bar (vote sets beating always-flat) for every feature-set child."""
    lines = ["# W10 compact feature sets (val, final weights)", "",
             "Generated by `python -m src.span_compare --report w10` (see its docstring). Every child is "
             "compared with its own parent on the same folds, seeds and val span. A comparison whose child "
             "and parent use the same data.feature_set is a control, reported but not part of the W10 verdict.",
             ""]
    table, comps = _comparison_table(results)
    lines += table
    fsv = factor_verdicts(comps)
    overall = w10_overall(fsv)
    lines += ["", "Per feature set (supported if better in at least one of its comparisons and worse in none):", "",
              "| Feature set | Comparisons (child vs parent: verdict) | Verdict |", "|---|---|---|"]
    for fs, d in fsv.items():
        lines.append(f"| `{fs}` | " + "; ".join(f"`{x['child']}` vs `{x['parent']}`: {x['verdict']}"
                                                for x in d["comparisons"]) + f" | {d['verdict']} |")
    supported = [fs for fs, d in fsv.items() if d["verdict"] == "supported"]
    lines += ["", f"W10 overall (supported if at least one feature set is supported): **{overall}**"
                  + (f" ({', '.join(supported)})" if supported else "") + ".", ""]
    odd = [fs for fs, d in fsv.items() if len(d["comparisons"]) != 2]
    if odd:
        lines += [f"Note: W10 expects 2 comparisons per feature set; {', '.join(f'`{x}`' for x in odd)} "
                  f"{'has' if len(odd) == 1 else 'have'} a different number here.", ""]
    lines += ["Candidacy bar (not a W10 criterion; needed to be named a confirmation candidate): vote "
              "fold-mean excess > always-flat's fold-mean excess in at least 3 of the 4 seed sets. Candidate = "
              "the feature set is supported, this comparison is better and the bar is met.", "",
              "| Child | Feature set | Feature-set verdict | Comparison verdict | Always-flat fold mean "
              "| Vote sets beating always-flat | Bar | Candidate |", "|---|---|---|---|---|---|---|---|"]
    for comp in comps:
        if is_control(comp):
            continue
        res, c = comp["res"], comp["c"]
        bar = flat_bar(res, c)
        fs_v = fsv[comp["child_factor"]]["verdict"]
        cand = fs_v == "supported" and comp["verdict"] == "better" and bar["met"]
        lines.append(f"| `{comp['child']}` | `{comp['child_factor']}` | {fs_v} | {comp['verdict']} | "
                     f"{_pct(bar['flat'])} | {bar['beats']}/{bar['n']} of {len(res['sets'])} | "
                     f"{'met' if bar['met'] else ('not met' if bar['complete'] else 'incomplete')} | "
                     f"{'yes' if cand else 'no'} |")
    lines.append("")
    return lines


def build(root, parent: str | None, children, seeds=ALL_SEEDS, verbose: bool = False, sets=ENSEMBLE_SETS,
          dose_response: bool = True, report: str = "w8", pairs=None):
    """report "w8" (default, unchanged W8 output), "w9" (equal spans, train − val gap, W9 verdicts,
    never a dose response), "w10" / "w11" (pairs = [(child, parent), ...], each child vs its own parent, the
    factor FACTORS[report]; parent / children unused). dose_response=False skips the 2nd-vs-1st child
    comparison."""
    if report not in REPORTS:
        raise ValueError(f"unknown report {report!r}; expected one of {REPORTS}")
    if (report in FACTORS) != bool(pairs):
        raise ValueError("pairs (CHILD:PARENT) are required by, and only used with, the w10 / w11 reports")
    h = Histories(root, verbose=verbose)
    factor_of: dict = {}
    if report in FACTORS:
        spec = FACTORS[report]
        results = []
        for child, par in pairs:
            res = compare(h, child, par, seeds, sets=sets, train_gap=True, shorts=report == "w11")
            check_equal_spans(res, report.upper())
            for key, name in (("a_factor", child), ("b_factor", par)):
                if name not in factor_of:
                    factor_of[name] = config_factor(h.root, name, res["folds"], seeds, spec["key"], spec["default"])
                res[key] = factor_of[name]
            res.update(report=report, factor_name=spec["name"])
            results.append((f"{child} vs {par}", res))
        check_common_val_span(results, report.upper())
        lines = w10_summary(results) if report == "w10" else w11_summary(results)
        section_fn = section_w10
    elif report == "w9":
        results = []
        for child in children:
            res = compare(h, child, parent, seeds, sets=sets, train_gap=True)
            check_equal_spans(res)
            results.append((f"{child} vs parent", res))
        lines = ["# W9 regularisation vs memorisation (val, final weights)", "",
                 "Generated by `python -m src.span_compare --report w9` (see its docstring). Every child is "
                 "compared with the parent on the same folds, seeds and val span; the gap is summary.json "
                 "final_train_sharpe − final_val_sharpe.", "",
                 "| Child | 1. gap lower | 2. single seeds | 3. vote sets | Verdict |", "|---|---|---|---|---|"]
        for _, res in results:
            c = criteria(res, "common")
            v = w9_verdict(c, len(res["sets"]))
            lines.append(f"| `{res['a']}` | {_yes(v['c1'])} ({_num(c.get('a_gap'), '{:.2f}')} vs "
                         f"{_num(c.get('b_gap'), '{:.2f}')}) | {_yes(v['c2'])} ({c['a_wins']}/{c['pairs']}) | "
                         f"{_yes(v['c3'])} ({c['ensembles']['vote']['a_higher']}/{c['ensembles']['vote']['n']}) | "
                         f"{v['verdict']} |")
        supported = [res["a"] for _, res in results if w9_verdict(criteria(res), len(res["sets"]))["verdict"] == "supported"]
        lines += ["", f"W9 overall (supported if at least one child is supported): "
                      f"**{'supported' if supported else 'not supported'}**"
                      + (f" ({', '.join(supported)})" if supported else "") + ".", ""]
        section_fn = section_w9
    else:
        results = [(f"{child} vs parent", compare(h, child, parent, seeds, sets=sets)) for child in children]
        lines = None
        section_fn = section
    if report == "w8" and dose_response and len(children) == 2:
        hi, lo = children[1], children[0]
        results.append((f"Dose response ({hi} vs {lo})", compare(h, hi, lo, seeds, sets=sets)))
    if lines is None:
        lines = ["# W8 common-span comparison (val, final weights)", "",
                 "Generated by `python -m src.span_compare` (see its docstring for the cut convention: "
                 "n_trades of a cut history does not count the trade into the position held at the span start, "
                 "at most 1 per episode).", ""]
    tidy = []
    for title, res in results:
        lines += section_fn(res, title)
        for kind in ("singles", "ensembles"):
            df = res[kind].copy()
            if len(df):
                df.insert(0, "kind", kind[:-1])
                df.insert(0, "comparison", f"{res['a']} vs {res['b']}")
                if report in FACTORS:
                    df.insert(2, "role", np.where(df["config"] == res["a"], "child", "parent"))
                    df.insert(3, FACTORS[report]["column"], df["config"].map(factor_of))
                    df.insert(4, "control", res["a_factor"] == res["b_factor"])
                    df = df[df["cut"] == "common"].drop(columns="cut")   # equal spans: "uncut" would repeat it
                tidy.append(df)
    csv = pd.concat(tidy, ignore_index=True) if tidy else pd.DataFrame()
    return "\n".join(lines), csv, results


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="W8 common-span comparison of windowed children vs their parent (val); "
                                            "--report w9 for the W9 regularisation comparison; --report w10 "
                                            "--pairs CHILD:PARENT ... for the W10 feature-set comparison; "
                                            "--report w11 --pairs ... for the W11 reward comparison.")
    p.add_argument("--root", required=True, help="e.g. runs/wf3")
    p.add_argument("--parent", help="required for w8 / w9")
    p.add_argument("--children", nargs="+", help="required for w8 / w9; the dose response compares the 2nd vs the 1st")
    p.add_argument("--pairs", nargs="+", metavar="CHILD:PARENT",
                   help="w10 / w11 only (and required there): each child compared with its own parent")
    p.add_argument("--seeds", type=int, nargs="+", default=list(ALL_SEEDS))
    p.add_argument("--out", default=None, help="write the markdown here")
    p.add_argument("--csv", default=None, help="write the tidy CSV here")
    p.add_argument("--report", choices=REPORTS, default="w8",
                   help="w8 (default): common-span W8 report; w9: equal spans, train − val gap, W9 verdicts, "
                        "no dose response; w10 / w11: --pairs, each child vs its own parent, W10 / W11 verdicts")
    p.add_argument("--no-dose-response", action="store_true",
                   help="skip the 2nd-vs-1st child comparison (W8 report with 2 children)")
    args = p.parse_args(argv)
    pairs = None
    if args.report in FACTORS:
        if not args.pairs or args.parent or args.children:
            p.error(f"--report {args.report} needs --pairs CHILD:PARENT ... (and no --parent / --children)")
        pairs = []
        for x in args.pairs:
            child, sep, par = x.partition(":")
            if not (sep and child and par) or ":" in par:
                p.error(f"--pairs: expected CHILD:PARENT, got {x!r}")
            pairs.append((child, par))
    else:
        if args.pairs:
            p.error("--pairs is only used with --report w10 / w11")
        if not args.parent or not args.children:
            p.error("the following arguments are required: --parent, --children")
    md, csv, results = build(args.root, args.parent, args.children, args.seeds,
                             dose_response=not args.no_dose_response, report=args.report, pairs=pairs)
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
