"""Every figure and table of the analysis notebooks (issue #2), from committed files only.

    .venv/bin/python -m scripts.make_figures [--out reports/figures]

Run from the repo root. Reads only results/*.csv and runs/**/{train_log.csv, summary.json,
val_history.pkl}: no env run, no data download, no eval-period data. The single exception is
the guarded eval figures, `fig_final_summary`'s eval slot and `fig_eval`: through `load_eval`, they
read the files src.run_eval writes in EVAL_DIR (eval_log.json + 3 CSVs) only once they all exist
and the log says "complete" (written once, at the very end, by the final evaluation); until then the
slot draws "pending" and `fig_eval` draws nothing. `fig_timeline` also reads configs/folds/*.yaml.

Each `fig_*` function writes one PNG into `out` and returns (path, table): the table is the
DataFrame of the numbers drawn, so the notebooks can display and quote them.
All returns are val excess return vs the market (buy & hold), in %, unless stated.
"""
from __future__ import annotations

import argparse
import textwrap
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path("results")
RUNS = Path("runs")
# The final evaluation's outputs (src/run_eval.py: DEFAULT_OUT, AGENT_CSV, BASELINE_CSVS, LOG_FILE).
# Guarded: only fig_final_summary passes EVAL_DIR on, to load_eval, which reads these 4 files only.
EVAL_DIR = Path("eval")
EVAL_CSVS = {"agent": "evaluation_results.csv", "buy_and_hold": "baseline_buy_and_hold.csv",
             "always_flat": "baseline_always_flat.csv"}
EVAL_LOG = "eval_log.json"
DEFAULT_OUT = Path("reports/figures")

BASELINE = "dqn_baseline"
# hypotheses.md, "Final result": final agent = candidate A (10-seed vote), unconfirmed (failed cf3).
CANDIDATE = "dqn_dueling_gamma0999"
CANDIDATE_LABEL = "Dueling + γ 0.999 (vote ensemble)"
SEEDS_BASE = [0, 1, 2, 3, 4]

# One colour per role, the same in every figure (dataviz reference palette, light mode).
C_BASE = "#257de0"     # dqn_baseline
C_CAND = "#f47230"     # leading candidate
C_FLAT = "#4d4d4d"     # always flat (dashed)
C_BH = "#00b894"       # buy & hold (dotted)
C_OTHER = "#9c9c9c"    # any other config / seed points
C_TEXT = "#191919"
C_POS = {"-1": "#ec4647", "0": "#bdbdbd", "0.5": "#a8c8f0", "1": "#5b9be6", "2": "#1f5fae"}

# Verdicts recorded in results/hypotheses.md (W4, W6, W8–W11), shown next to the child.
VERDICTS = {
    ("single", "dqn_double"): "W4: not supported",
    ("wf3", "dqn_dueling_gamma0999_win24"): "W8: rejected",
    ("wf3", "dqn_dueling_gamma0999_win72"): "W8: rejected",
    ("wf3", "dqn_dueling_gamma0999_hid32x32"): "W9: memorisation only",
    ("wf3", "dqn_dueling_gamma0999_hid64"): "W9: memorisation only",
    ("wf3", "dqn_dueling_gamma0999_drop02"): "W9: memorisation only",
    ("wf3", "dqn_dueling_gamma0999_steps150k"): "W9: memorisation only",
    ("wf3", "dqn_dueling_gamma0999_wd1e-4"): "W9: rejected (exact no-op)",
    ("wf3", "dqn_dueling_gamma0999_clip5_rv"): "W10: worse",
    ("wf3", "dqn_dueling_gamma0999_clip5_tech"): "W10: worse",
    ("wf3", "dqn_dueling_gamma0999_clip5_time"): "W10: inconclusive",
    ("wf3", "dqn_dueling_gamma0999_clip5_drop02_rv"): "W10: inconclusive",
    ("wf3", "dqn_dueling_gamma0999_clip5_drop02_tech"): "W10: better",
    ("wf3", "dqn_dueling_gamma0999_clip5_drop02_time"): "W10: better",
    ("wf3", "dqn_dueling_gamma0999_rexcess"): "W11: inconclusive",
    ("wf3", "dqn_dueling_gamma0999_rtrade"): "W11: inconclusive",
    ("wf3", "dqn_dueling_gamma0999_rdd"): "W11: inconclusive",
}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "font.size": 11, "axes.titlesize": 13,
    "axes.labelsize": 11, "legend.fontsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.edgecolor": "#888888",
    "text.color": C_TEXT, "axes.labelcolor": C_TEXT, "figure.facecolor": "white",
})


# ----------------------------------------------------------------------------- loading
def load_experiments(results: Path = RESULTS) -> pd.DataFrame:
    d = pd.read_csv(results / "experiments.csv")
    d["fold_set"] = d["fold_set"].fillna("single")
    return d


def load_baselines(results: Path = RESULTS) -> pd.DataFrame:
    """Non-RL baselines on train/val (results/baselines_trainval.csv), mean over seeds."""
    b = pd.read_csv(results / "baselines_trainval.csv")
    return b.groupby(["split", "baseline"], as_index=False)[
        ["portfolio_return", "market_return", "excess_return", "sharpe", "n_trades"]].mean()


def _val_ref(results: Path = RESULTS) -> dict[str, float]:
    b = load_baselines(results)
    v = b[b.split == "val"].set_index("baseline")["excess_return"]
    return {k: float(v[k]) for k in v.index}


def wf3_always_flat(results: Path = RESULTS) -> pd.Series:
    """Always-flat val excess per wf3 fold (= −market return of the fold)."""
    w = pd.read_csv(results / "walkforward_wf3.csv")
    m = w[(w.config_name == "market") & (w.stat == "value")]
    return pd.Series(-m["value"].to_numpy(), index=m["fold"].astype(int).to_numpy(), name="always_flat")


def _seed_runs(d: pd.DataFrame, fold_set: str) -> pd.DataFrame:
    s = d[(d.run_kind == "seed") & (d.fold_set == fold_set)].copy()
    s["fold"] = s["fold"].fillna(0).astype(int)
    s["seed"] = s["seed"].astype(int)
    return s


def _ensembles(d: pd.DataFrame) -> pd.DataFrame:
    """Ensemble rows with explicit mode and seed set; legacy 'ensemble_final' = mean-Q of s0-4."""
    e = d[d.run_kind == "ensemble"].copy()
    e["mode"] = e["mode"].fillna("mean_q")
    e["seeds"] = e["members"].map(lambda m: json.loads(m)).map(lambda m: f"s{m[0]}-{m[-1]}")
    e["fold"] = e["fold"].astype(int)
    return e


def _pct(x):
    return 100.0 * np.asarray(x, dtype=float)


def _refs(ax, flat: float, bh: float = 0.0, axis: str = "y", label: bool = True):
    line = ax.axhline if axis == "y" else ax.axvline
    line(100 * flat, color=C_FLAT, ls="--", lw=1.5, label="always flat" if label else None)
    line(100 * bh, color=C_BH, ls=":", lw=2, label="buy & hold" if label else None)


def _save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------- 02 baseline
def fig_learning_curves(out: Path = DEFAULT_OUT, runs: Path = RUNS, results: Path = RESULTS):
    """dqn_baseline, single val window: val excess vs step (mean ± std, seeds), plus Q mean."""
    evals, train = [], []
    for s in SEEDS_BASE:
        log = pd.read_csv(runs / BASELINE / f"seed{s}" / "train_log.csv")
        ev = log[log.kind == "eval"][["step", "val_excess_return"]].assign(seed=s)
        tr = log[log.kind == "train"][["step", "loss", "q_or_value_mean"]].assign(seed=s)
        evals.append(ev)
        train.append(tr)
    ev = pd.concat(evals)
    tr = pd.concat(train)
    ref = _val_ref(results)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for s, g in ev.groupby("seed"):
        a1.plot(g.step / 1e3, _pct(g.val_excess_return), color=C_BASE, lw=0.8, alpha=0.35,
                label="single seed" if s == 0 else None)
    st = ev.groupby("step").val_excess_return.agg(["mean", "std"]).reset_index()
    a1.fill_between(st.step / 1e3, _pct(st["mean"] - st["std"]), _pct(st["mean"] + st["std"]),
                    color=C_BASE, alpha=0.15, lw=0, label="mean ± std (5 seeds)")
    a1.plot(st.step / 1e3, _pct(st["mean"]), color=C_BASE, lw=2.2, label="dqn_baseline mean")
    _refs(a1, ref["always_flat"], ref["buy_and_hold"])
    a1.set(title="Baseline learning curve on val (2026-06-17 → 08-17)",
           xlabel="training step (thousands)", ylabel="val excess return vs market (%)")
    a1.legend(loc="lower right", ncol=2)

    q = tr.dropna(subset=["q_or_value_mean"]).groupby("step").q_or_value_mean.agg(["mean", "std"])
    a2.fill_between(q.index / 1e3, q["mean"] - q["std"], q["mean"] + q["std"], color=C_BASE,
                    alpha=0.15, lw=0, label="mean ± std (5 seeds)")
    a2.plot(q.index / 1e3, q["mean"], color=C_BASE, lw=2, label="mean Q value")
    a2.set(title="Mean Q value during training", xlabel="training step (thousands)",
           ylabel="mean Q(s, a) (reward units)")
    a2.legend(loc="upper left")
    fig.tight_layout()
    table = st.assign(mean=lambda t: _pct(t["mean"]), std=lambda t: _pct(t["std"])).rename(
        columns={"mean": "val_excess_mean_%", "std": "val_excess_std_%"})
    return _save(fig, out, "02_learning_curves"), table


def fig_equity_curves(out: Path = DEFAULT_OUT, runs: Path = RUNS):
    """Best checkpoint per seed on val: portfolio value / initial vs buy & hold and always flat."""
    fig, ax = plt.subplots(figsize=(12, 5))
    shades = ["#0b3d7a", "#1f5fae", "#257de0", "#5b9be6", "#8fbaf0"]
    rows = []
    close = None
    for s, c in zip(SEEDS_BASE, shades):
        h = pd.read_pickle(runs / BASELINE / f"seed{s}" / "val_history.pkl")
        eq = h.portfolio_valuation / h.portfolio_valuation.iloc[0]
        ax.plot(h.date, eq, color=c, lw=1.3, label=f"seed {s} (best ckpt)")
        rows.append({"seed": s, "final_value": float(eq.iloc[-1])})
        if close is None:
            close = h.data_close / h.data_close.iloc[0]
            dates = h.date
    ax.plot(dates, close, color=C_BH, lw=2, ls=":", label="buy & hold")
    ax.axhline(1.0, color=C_FLAT, ls="--", lw=1.5, label="always flat")
    ax.set(title="dqn_baseline best checkpoints on val vs buy & hold (picked on this same window)",
           xlabel="date (UTC)", ylabel="portfolio value (start = 1)")
    ax.legend(ncol=4, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    rows.append({"seed": "buy & hold", "final_value": float(close.iloc[-1])})
    rows.append({"seed": "always flat", "final_value": 1.0})
    return _save(fig, out, "02_equity_curves"), pd.DataFrame(rows)


def fig_action_distribution(out: Path = DEFAULT_OUT, runs: Path = RUNS):
    """Share of val steps at each position, best checkpoint and final weights, per seed."""
    rows = []
    for s in SEEDS_BASE:
        js = json.loads((runs / BASELINE / f"seed{s}" / "summary.json").read_text())
        for w in ("best", "final"):
            rows.append({"seed": s, "weights": w, **js[f"{w}_val_action_dist"]})
    t = pd.DataFrame(rows).fillna(0.0)
    pos = [p for p in ["-1", "0", "0.5", "1", "2"] if p in t.columns]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, w in zip(axes, ("best", "final")):
        g = t[t.weights == w].set_index("seed")
        left = np.zeros(len(g))
        for p in pos:
            ax.barh([f"seed {i}" for i in g.index], 100 * g[p], left=left, color=C_POS[p],
                    edgecolor="white", linewidth=2, label=f"position {p}")
            left += 100 * g[p].to_numpy()
        ax.set(title=f"{'Best checkpoint' if w == 'best' else 'Final weights'}",
               xlabel="share of val steps (%)", xlim=(0, 100))
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), title="position")
    fig.suptitle("dqn_baseline: positions held on val (−1 = short, 0 = flat, 2 = 2× long)", y=1.02)
    fig.tight_layout()
    t[pos] = 100 * t[pos]
    return _save(fig, out, "02_action_distribution"), t


def fig_best_vs_final(out: Path = DEFAULT_OUT, results: Path = RESULTS):
    """W1/W4 evidence: best checkpoint (picked on val) vs final weights, per seed, val excess."""
    d = _seed_runs(load_experiments(results), "single")
    b = d[d.config_name == BASELINE].sort_values("seed")
    ref = _val_ref(results)
    fig, ax = plt.subplots(figsize=(8, 5))
    for _, r in b.iterrows():
        ax.plot([0, 1], _pct([r.best_val_excess_return, r.final_val_excess_return]),
                color=C_BASE, lw=1.2, alpha=0.6, marker="o", ms=8)
        ax.annotate(f"seed {r.seed}", (1, 100 * r.final_val_excess_return), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9)
    m = b[["best_val_excess_return", "final_val_excess_return"]].mean()
    ax.plot([0, 1], _pct(m), color=C_BASE, lw=3, marker="D", ms=10, label="mean of 5 seeds")
    _refs(ax, ref["always_flat"], ref["buy_and_hold"])
    ax.set_xticks([0, 1], ["best checkpoint\n(max of 30 val evals)", "final weights\n(300k steps)"])
    ax.set_xlim(-0.3, 1.4)
    ax.set(title="Baseline: best-of-30 vs final weights on val (W1, W4)",
           ylabel="val excess return vs market (%)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    t = b[["seed", "best_step", "best_val_excess_return", "final_val_excess_return",
           "best_val_sharpe", "final_val_sharpe", "best_val_n_trades", "final_val_n_trades"]].copy()
    for c in ("best_val_excess_return", "final_val_excess_return"):
        t[c] = 100 * t[c]
    return _save(fig, out, "02_best_vs_final"), t.rename(columns=lambda c: c.replace("excess_return", "excess_%"))


# ----------------------------------------------------------------------------- 03 experiments
def paired_deltas(d: pd.DataFrame, fold_set: str, results: Path = RESULTS) -> pd.DataFrame:
    """Per (child, fold, seed): Δ final val excess vs the parent on the same fold and seed.

    W8 window children are compared on the common val span (results/w8_common_span.csv), as
    pre-declared in hypotheses.md; everything else uses the experiment log as is.
    """
    s = _seed_runs(d, fold_set)
    key = ["fold", "seed"]
    val = s.set_index(["config_name", *key])["final_val_excess_return"]
    rows = []
    for child, g in s[s.parent.notna()].groupby("config_name"):
        parent = g.parent.iloc[0]
        if child.endswith(("_win24", "_win72")) and fold_set == "wf3":
            w = pd.read_csv(results / "w8_common_span.csv")
            w = w[(w.comparison == f"{child} vs {parent}") & (w.kind == "single") & (w.cut == "common")]
            p = w.pivot_table(index=key, columns="config", values="excess_return")
            delta = (p[child] - p[parent]).rename("delta")
            span = "common span"
        else:
            pv = val.loc[parent] if parent in val.index.get_level_values(0) else pd.Series(dtype=float)
            delta = (val.loc[child] - pv).dropna().rename("delta")
            span = "full"
        for (f, sd), v in delta.items():
            rows.append({"config": child, "parent": parent, "group": g.group.iloc[0],
                         "change": g.change.iloc[0], "fold": f, "seed": sd, "delta": v, "span": span})
    return pd.DataFrame(rows)


def fig_experiment_group(group: str, out: Path = DEFAULT_OUT, results: Path = RESULTS):
    """One experiment group: Δ final val excess vs parent, paired points + mean, single and wf3."""
    d = load_experiments(results)
    panels = []
    for fs in ("single", "wf3"):
        p = paired_deltas(d, fs, results)
        p = p[p.group == group] if len(p) else p
        if len(p):
            panels.append((fs, p))
    fig, axes = plt.subplots(1, len(panels), figsize=(8.5 * len(panels) + (2 if len(panels) == 1 else 0), 0.75 * max(
        len(p.config.unique()) for _, p in panels) + 2.2), squeeze=False)
    table = []
    for ax, (fs, p) in zip(axes[0], panels):
        summ = p.groupby(["config", "parent", "change", "span"]).delta.agg(
            n_pairs="count", delta_mean="mean", n_beat=lambda x: int((x > 0).sum()),
            n_tie=lambda x: int((x == 0).sum())).reset_index()
        summ = summ.sort_values("delta_mean").reset_index(drop=True)
        rng = np.random.default_rng(0)
        for i, r in summ.iterrows():
            x = _pct(p[p.config == r.config].delta)
            ax.scatter(x, i + rng.uniform(-0.18, 0.18, len(x)), s=14, color=C_OTHER, alpha=0.7,
                       label="one (fold, seed) pair" if i == 0 else None, zorder=2)
            col = C_CAND if r.config == CANDIDATE else C_TEXT
            ax.scatter(100 * r.delta_mean, i, marker="D", s=70, color=col, edgecolor="white",
                       zorder=3, label="paired mean" if i == 0 else None)
            verdict = VERDICTS.get((fs, r.config), "")
            ties = f" ({r.n_tie} ties)" if r.n_tie else ""  # identical results are not losses
            note = f"beats parent {r.n_beat}/{r.n_pairs}{ties}" + (f" · {verdict}" if verdict else "")
            ax.annotate(note, (1.0, i), xycoords=("axes fraction", "data"), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.axvline(0, color=C_TEXT, lw=1)
        labels = [textwrap.fill(f"{r.change}{' (common span)' if r.span == 'common span' else ''}", 30)
                  + f"\nvs {r.parent}"
                  for r in summ.itertuples()]
        ax.set_yticks(range(len(summ)), labels, fontsize=9)
        ax.set_ylim(-0.6, len(summ) - 0.4)
        ax.grid(axis="y", visible=False)
        where = "single val window, 5 seeds" if fs == "single" else "wf3: 3 folds × seeds"
        ax.set(title=f"{where}", xlabel="Δ final val excess vs parent (percentage points)")
        ax.legend(loc="lower right", fontsize=8)
        table.append(summ.assign(fold_set=fs))
    fig.suptitle(f"Experiment group '{group}': each child vs its parent (final weights, val)", y=1.0)
    fig.tight_layout()
    t = pd.concat(table, ignore_index=True)
    t["delta_mean"] = 100 * t["delta_mean"]
    t = t.rename(columns={"delta_mean": "delta_mean_pp"})
    return _save(fig, out, f"03_group_{group}"), t


def experiment_groups(results: Path = RESULTS) -> list[str]:
    d = load_experiments(results)
    g = d[(d.run_kind == "seed") & d.parent.notna()].group.dropna().unique()
    return sorted(g)


def fig_walkforward(out: Path = DEFAULT_OUT, results: Path = RESULTS):
    """wf3: final-weight val excess per config, per fold (seed points + mean), always flat per fold."""
    s = _seed_runs(load_experiments(results), "wf3")
    flat = wf3_always_flat(results)
    order = (s.groupby("config_name").final_val_excess_return.mean().sort_values().index.tolist())
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.42 * len(order) + 2.5), sharey=True)
    rows = []
    for ax, f in zip(axes, sorted(flat.index)):
        for i, c in enumerate(order):
            x = s[(s.config_name == c) & (s.fold == f)].final_val_excess_return
            col = C_BASE if c == BASELINE else C_CAND if c == CANDIDATE else C_OTHER
            ax.scatter(_pct(x), np.full(len(x), i), s=12, color=col, alpha=0.45, zorder=2)
            ax.scatter(100 * x.mean(), i, marker="D", s=55, color=col, edgecolor="white", zorder=3)
            rows.append({"config": c, "fold": f, "n": len(x), "mean_%": 100 * x.mean(),
                         "std_%": 100 * x.std(), "beat_flat": int((x > flat[f]).sum())})
        _refs(ax, flat[f], 0.0, axis="x", label=(f == 1))
        ax.set(title=f"fold {f} (market {-100 * flat[f]:+.1f}%)",
               xlabel="final val excess vs market (%)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)), order, fontsize=9)
    h = [plt.Line2D([], [], marker="D", ls="", color=C_BASE, label="dqn_baseline (mean)"),
         plt.Line2D([], [], marker="D", ls="", color=C_CAND, label=f"{CANDIDATE} (mean)"),
         plt.Line2D([], [], marker="D", ls="", color=C_OTHER, label="other config (mean)"),
         plt.Line2D([], [], marker="o", ls="", color=C_OTHER, alpha=0.5, label="one seed"),
         plt.Line2D([], [], color=C_FLAT, ls="--", label="always flat"),
         plt.Line2D([], [], color=C_BH, ls=":", lw=2, label="buy & hold")]
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Walk-forward (wf3): final weights per config, per fold", y=1.0)
    fig.tight_layout()
    t = pd.DataFrame(rows)
    allf = s.groupby("config_name").final_val_excess_return.agg(["count", "mean", "std"])
    allf = (100 * allf[["mean", "std"]]).assign(n=allf["count"]).rename(
        columns={"mean": "mean_all_folds_%", "std": "std_all_folds_%"}).sort_values("mean_all_folds_%")
    return _save(fig, out, "03_walkforward"), allf.join(
        t.pivot(index="config", columns="fold", values="mean_%").add_prefix("fold"))


def fig_ensembles(out: Path = DEFAULT_OUT, results: Path = RESULTS):
    """wf3 fold-mean excess: single seeds vs 5- and 10-seed ensembles (mean-Q, vote)."""
    d = load_experiments(results)
    s = _seed_runs(d, "wf3")
    e = _ensembles(d)
    flat = wf3_always_flat(results)
    configs = [c for c in [BASELINE, CANDIDATE, "dqn_dueling_gamma0999_drop02"]
               if (e.config_name == c).any()]
    sets = ["s0-4", "s5-9", "s10-14", "s5-14"]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    rows = []
    for i, c in enumerate(configs):
        col = C_BASE if c == BASELINE else C_CAND if c == CANDIDATE else C_OTHER
        per_seed = s[s.config_name == c].groupby("seed").final_val_excess_return.mean()
        x0 = i * 6
        ax.scatter(np.full(len(per_seed), x0) + np.random.default_rng(i).uniform(-0.25, 0.25, len(per_seed)),
                   _pct(per_seed), s=16, color=col, alpha=0.4, label="single seed" if i == 0 else None)
        ax.errorbar(x0, 100 * per_seed.mean(), yerr=100 * per_seed.std(), fmt="D", color=col,
                    ms=8, capsize=4, label="single seeds mean ± std" if i == 0 else None)
        rows.append({"config": c, "variant": "single seeds", "mode": "", "fold_mean_%": 100 * per_seed.mean(),
                     "n": len(per_seed)})
        for j, st in enumerate(sets, start=1):
            for mode, mk, dx in (("mean_q", "s", -0.15), ("vote", "^", 0.15)):
                v = e[(e.config_name == c) & (e.seeds == st) & (e["mode"] == mode)].val_excess_return
                if len(v) != 3:
                    continue
                ax.scatter(x0 + j + dx, 100 * v.mean(), marker=mk, s=70, color=col, edgecolor=C_TEXT,
                           linewidth=0.6, zorder=3,
                           label=(("mean-Q ensemble" if mode == "mean_q" else "vote ensemble")
                                  if i == 0 and j == 1 else None))
                rows.append({"config": c, "variant": st, "mode": mode, "fold_mean_%": 100 * v.mean(), "n": 3,
                             "positive_folds": int((v > 0).sum())})
    ticks, labels = [], []
    for i, c in enumerate(configs):
        ticks += [i * 6 + k for k in range(5)]
        labels += [f"single\n{c.replace('dqn_', '')}" if k == 0 else sets[k - 1] for k in range(5)]
    ax.set_xticks(ticks, labels, fontsize=8)
    _refs(ax, flat.mean(), 0.0)
    ax.set(title="Seed ensembles vs single seeds on wf3 (mean over 3 folds, final weights)",
           ylabel="fold-mean val excess vs market (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=6, fontsize=9)
    fig.tight_layout()
    return _save(fig, out, "03_ensembles"), pd.DataFrame(rows)


def load_eval(eval_dir: Path) -> pd.DataFrame | None:
    """The final evaluation's results, exactly as src.run_eval writes them, or None if not complete.

    Reads only EVAL_LOG and the three EVAL_CSVS in `eval_dir`, and only when every one of them
    exists and the log says status "complete" (run_eval writes "started" before the first episode).
    One row per agent: mean ± std of `excess_return` over the episodes of its CSV (the notebook's
    evaluate_agent columns: episode, portfolio_return, market_return, excess_return, steps,
    total_reward).
    """
    paths = [eval_dir / EVAL_LOG, *(eval_dir / f for f in EVAL_CSVS.values())]
    if not all(p.exists() for p in paths):
        return None
    log = json.loads((eval_dir / EVAL_LOG).read_text())
    if log.get("status") != "complete":
        return None
    seeds = log.get("seeds") or []
    agent_label = (f"final agent: {log.get('config_name')} ({log.get('mode')}, "
                   f"{len(seeds)} seeds)")
    labels = {"agent": agent_label, "buy_and_hold": "buy & hold", "always_flat": "always flat"}
    rows = []
    for key, fname in EVAL_CSVS.items():
        df = pd.read_csv(eval_dir / fname)
        rows.append({"agent": labels[key], "key": key, "n_episodes": len(df),
                     "excess_%": 100 * df["excess_return"].mean(),
                     "std_%": 100 * df["excess_return"].std(),
                     "market_%": 100 * df["market_return"].mean(),
                     "portfolio_%": 100 * df["portfolio_return"].mean(),
                     "portfolio_std_%": 100 * df["portfolio_return"].std()})
    return pd.DataFrame(rows)


def fig_final_summary(out: Path = DEFAULT_OUT, results: Path = RESULTS, eval_dir: Path = EVAL_DIR):
    """dqn_baseline vs leading candidate vs non-RL baselines: single val window, wf3, eval slot."""
    d = load_experiments(results)
    b = load_baselines(results)
    bv = b[b.split == "val"].set_index("baseline")["excess_return"]
    single = _seed_runs(d, "single")
    wf = _seed_runs(d, "wf3")
    e = _ensembles(d)
    flat = wf3_always_flat(results)

    def sm(c):
        return single[single.config_name == c].final_val_excess_return

    cand_vote = e[(e.config_name == CANDIDATE) & (e["mode"] == "vote")]
    base_vote = e[(e.config_name == BASELINE) & (e["mode"] == "vote")]
    rows = [
        ("single", "dqn_baseline (final, 5 seeds)", sm(BASELINE).mean(), sm(BASELINE).std(), C_BASE),
        ("single", f"{CANDIDATE} (final, 5 seeds)", sm(CANDIDATE).mean(), sm(CANDIDATE).std(), C_CAND),
        ("single", "always flat", bv["always_flat"], np.nan, C_FLAT),
        ("single", "buy & hold", bv["buy_and_hold"], np.nan, C_BH),
        ("single", "random (5 seeds)", bv["random"], np.nan, C_OTHER),
        ("single", "MA crossover 24/168 h", bv["ma_crossover"], np.nan, C_OTHER),
    ]
    base_wf = wf[wf.config_name == BASELINE].groupby("seed").final_val_excess_return.mean()
    cand_wf = wf[wf.config_name == CANDIDATE].groupby("seed").final_val_excess_return.mean()
    bvs = base_vote.groupby("seeds").val_excess_return.mean()
    cvs = cand_vote.groupby("seeds").val_excess_return.mean()
    rows += [
        ("wf3", "dqn_baseline single seeds (15)", base_wf.mean(), base_wf.std(), C_BASE),
        ("wf3", "dqn_baseline vote ensembles (4 sets)", bvs.mean(), bvs.std(), C_BASE),
        ("wf3", f"{CANDIDATE} single seeds (15)", cand_wf.mean(), cand_wf.std(), C_CAND),
        ("wf3", f"{CANDIDATE_LABEL} (4 sets)", cvs.mean(), cvs.std(), C_CAND),
        ("wf3", "always flat", flat.mean(), np.nan, C_FLAT),
        ("wf3", "buy & hold", 0.0, np.nan, C_BH),
    ]
    t = pd.DataFrame(rows, columns=["window", "agent", "excess", "std", "color"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    titles = {"single": "Single val window 2026-06-17 → 08-17",
              "wf3": "wf3: mean over 3 folds (2026-02 → 08)"}
    for ax, w in zip(axes[:2], ("single", "wf3")):
        g = t[t.window == w].reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        ax.barh(y, 100 * g.excess, xerr=100 * g["std"].fillna(0), color=g.color, height=0.6,
                capsize=3, error_kw={"lw": 1, "ecolor": C_TEXT})
        for yi, v, sd in zip(y, g.excess, g["std"].fillna(0)):
            end = v + sd if v >= 0 else v - sd
            ax.annotate(f"{100 * v:+.1f}%", (100 * end, yi), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=9)
        ax.set_yticks(y, g.agent, fontsize=9)
        ax.axvline(0, color=C_TEXT, lw=1)
        ax.grid(axis="y", visible=False)
        ax.set(title=titles[w], xlabel="val excess return vs market (%), bars ± std")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 10, hi + 6)
    a3 = axes[2]
    ev_tab = load_eval(eval_dir)
    if ev_tab is not None:
        y = np.arange(len(ev_tab))[::-1]
        a3.barh(y, ev_tab["excess_%"], xerr=ev_tab["std_%"].fillna(0), height=0.6, capsize=3,
                color=[C_CAND, C_BH, C_FLAT][: len(ev_tab)], error_kw={"lw": 1, "ecolor": C_TEXT})
        for yi, v, sd in zip(y, ev_tab["excess_%"], ev_tab["std_%"].fillna(0)):
            end = v + sd if v >= 0 else v - sd
            a3.annotate(f"{v:+.1f}%", (end, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        va="center", ha="left" if v >= 0 else "right", fontsize=9)
        a3.set_yticks(y, [textwrap.fill(a, 22) for a in ev_tab["agent"]], fontsize=9)
        a3.axvline(0, color=C_TEXT, lw=1)
        a3.grid(axis="y", visible=False)
        lo, hi = a3.get_xlim()
        a3.set_xlim(lo - 3, hi + 3)
        a3.set(title="Eval 2026-08-17 → 09-17 (run once)",
               xlabel=f"eval excess vs market (%)\nmean ± std over {int(ev_tab['n_episodes'].iloc[0])} episodes")
    else:
        a3.text(0.5, 0.5, "eval: run once\nat the end:\npending", ha="center", va="center",
                fontsize=13, transform=a3.transAxes, color=C_FLAT)
        a3.set(title="Eval 2026-08-17 → 09-17", xticks=[], yticks=[])
        for sp in a3.spines.values():
            sp.set_visible(True)
            sp.set_linestyle("--")
            sp.set_color(C_OTHER)
        a3.grid(False)
    fig.suptitle("Final summary: baseline vs leading candidate vs non-RL baselines (final weights, val)", y=1.02)
    fig.tight_layout()
    tab = t.drop(columns="color").assign(excess=lambda x: 100 * x.excess, std=lambda x: 100 * x["std"]).rename(
        columns={"excess": "excess_%", "std": "std_%"})
    if ev_tab is not None:
        tab = pd.concat([tab, ev_tab.assign(window="eval")[["window", "agent", "excess_%", "std_%"]]],
                        ignore_index=True)
    return _save(fig, out, "03_final_summary"), tab


def fig_baselines(out: Path = DEFAULT_OUT, results: Path = RESULTS):
    """The bar to clear: non-RL baselines on train and val, and the baseline DQN (best / final) on val."""
    b = pd.read_csv(results / "baselines_trainval.csv")
    g = b.groupby(["baseline", "split"]).excess_return.agg(["mean", "std"]).reset_index()
    names = {"buy_and_hold": "buy & hold", "always_flat": "always flat", "random": "random (5 seeds)",
             "ma_crossover": "MA crossover 24/168 h"}
    single = _seed_runs(load_experiments(results), "single")
    base = single[single.config_name == BASELINE]
    dqn = [("baseline DQN, best checkpoint", base.best_val_excess_return),
           ("baseline DQN, final weights", base.final_val_excess_return)]
    rows = [(names[k], sp, m, sd) for k, sp, m, sd in g.itertuples(index=False) if k in names]
    rows += [(n, "val", v.mean(), v.std()) for n, v in dqn]
    t = pd.DataFrame(rows, columns=["agent", "split", "excess", "std"])
    order = list(names.values()) + [n for n, _ in dqn]
    y = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for off, sp, colr in ((0.2, "train", "#a8c8f0"), (-0.2, "val", C_BASE)):
        tt = t[t.split == sp].set_index("agent").reindex(order)
        vals = 100 * tt["excess"].to_numpy()
        ax.barh(y + off, vals, 0.38, xerr=100 * tt["std"].fillna(0).to_numpy(), color=colr, label=sp,
                capsize=2, error_kw={"lw": 1, "ecolor": C_TEXT})
        sds = 100 * tt["std"].fillna(0).to_numpy()
        for yi, v, sd in zip(y + off, vals, sds):
            if np.isfinite(v):
                end = v + sd if v >= 0 else v - sd
                ax.annotate(f"{v:+.1f}%", (end, yi), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                            va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_yticks(y, order, fontsize=10)
    ax.axvline(0, color=C_TEXT, lw=1)
    ax.grid(axis="y", visible=False)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo - 8, hi + 8)
    ax.legend(loc="lower right", frameon=False)
    ax.set(xlabel="excess return vs market (%), mean ± std over seeds",
           title="The bar to clear: in a falling market, doing nothing beats buying")
    fig.tight_layout()
    return _save(fig, out, "02_baselines"), t.assign(excess=lambda x: 100 * x.excess, std=lambda x: 100 * x["std"])


def fig_eval(out: Path = DEFAULT_OUT, eval_dir: Path = EVAL_DIR):
    """The one-shot eval month: portfolio return of the final agent vs buy & hold and always flat.

    Same guard as the eval slot of fig_final_summary: everything comes from load_eval, so nothing
    is drawn (and None is returned) until the final evaluation is complete.
    """
    ev = load_eval(eval_dir)
    if ev is None:
        return None
    colors = {"agent": C_CAND, "buy_and_hold": C_BH, "always_flat": C_FLAT}
    y = np.arange(len(ev))[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.barh(y, ev["portfolio_%"], xerr=ev["portfolio_std_%"].fillna(0), height=0.6, capsize=3,
            color=[colors[k] for k in ev["key"]], error_kw={"lw": 1, "ecolor": C_TEXT})
    for yi, v, sd in zip(y, ev["portfolio_%"], ev["portfolio_std_%"].fillna(0)):
        ax.annotate(f"{v:+.1f}%", (max(v, 0) + sd, yi), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=12, fontweight="bold")
    # "final agent: <config> (vote, 10 seeds)" -> "final agent\n(vote, 10 seeds)"
    labels = {"buy_and_hold": "buy & hold", "always_flat": "always flat"}
    ax.set_yticks(y, [labels.get(k) or "final agent\n(" + a.split("(")[-1] for k, a in zip(ev["key"], ev["agent"])],
                  fontsize=11)
    ax.axvline(0, color=C_TEXT, lw=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(-2, ev["portfolio_%"].min() - 2), ev["portfolio_%"].max() + 6)
    n = int(ev["n_episodes"].iloc[0])
    ax.set(title=f"Eval 2026-08-17 → 09-17, run once: BTC {ev['market_%'].iloc[0]:+.1f}%",
           xlabel=f"portfolio return over the eval month (%), mean ± std over {n} episodes")
    fig.tight_layout()
    return _save(fig, out, "03_eval"), ev.drop(columns="key")


# Interface contract (issue #2): the default split and the locked eval period. Labels only.
CONTRACT_PERIODS = [("train", "2025-08-17", "2026-06-17"), ("val", "2026-06-17", "2026-08-17"),
                    ("eval (run once)", "2026-08-17", "2026-09-17")]
FOLD_CONFIGS = Path("configs/folds")


def fig_timeline(out: Path = DEFAULT_OUT, folds_dir: Path = FOLD_CONFIGS):
    """Every window used: the contract split, the wf3 and cf3 folds (1-year train + 2-month val)."""
    import yaml

    rows = [("contract", name, pd.Timestamp(a), pd.Timestamp(b)) for name, a, b in CONTRACT_PERIODS]
    for fs in ("cf3", "wf3"):
        folds = yaml.safe_load((folds_dir / f"{fs}.yaml").read_text())["folds"]
        for k, f in enumerate(folds, 1):
            v0, v1 = pd.Timestamp(f["val_start"]), pd.Timestamp(f["val_end"])
            rows.append((fs, f"{fs} fold {k} train", v0 - pd.DateOffset(years=1), v0))
            rows.append((fs, f"{fs} fold {k} val", v0, v1))
    t = pd.DataFrame(rows, columns=["set", "window", "start", "end"])

    lanes = ["contract", "wf3 fold 1", "wf3 fold 2", "wf3 fold 3", "cf3 fold 1", "cf3 fold 2", "cf3 fold 3"]
    ypos = {lane: len(lanes) - 1 - i for i, lane in enumerate(lanes)}
    col = {"train": C_BASE, "val": C_CAND, "eval (run once)": "#c0392b"}
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for _, r in t.iterrows():
        lane = "contract" if r.set == "contract" else r.window.rsplit(" ", 1)[0]
        kind = r.window if r.set == "contract" else r.window.rsplit(" ", 1)[1]
        if r.set == "contract":
            c, alpha = col[kind], 1.0
        else:
            c, alpha = (C_OTHER, 0.45) if kind == "train" else ("#6c3fb5" if r.set == "cf3" else C_FLAT, 1.0)
        ax.barh(ypos[lane], (r.end - r.start).days, left=r.start, height=0.55, color=c, alpha=alpha)
        if r.set == "contract":
            ax.text(r.start + (r.end - r.start) / 2, ypos[lane], kind.split(" ")[0], ha="center",
                    va="center", color="white", fontsize=9, fontweight="bold")
    ax.axvline(pd.Timestamp(CONTRACT_PERIODS[2][1]), color="#c0392b", ls="--", lw=1.2)
    ax.set_xlim(t.start.min() - pd.Timedelta(days=20), t.end.max() + pd.Timedelta(days=20))
    ax.set_yticks(list(ypos.values()), ["contract split", *lanes[1:]], fontsize=10)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C_OTHER, alpha=0.45, label="fold train (1 year)"),
                       Patch(color=C_FLAT, label="wf3 val (selection)"),
                       Patch(color="#6c3fb5", label="cf3 val (confirmation, once)")],
              loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3, frameon=False)
    ax.set(title="Every data window: selection on wf3, one confirmation on cf3, one eval at the end")
    fig.tight_layout()
    return _save(fig, out, "01_timeline"), t


def fig_all_configs_wf3(out: Path = DEFAULT_OUT, results: Path = RESULTS):
    """The whole search on wf3: every config's final-weight val excess (single seeds and vote ensembles)."""
    d = load_experiments(results)
    wf = _seed_runs(d, "wf3")
    per_seed = wf.groupby(["config_name", "seed"]).final_val_excess_return.mean().reset_index()
    s = per_seed.groupby("config_name").final_val_excess_return.agg(["mean", "std", "count"])
    e = _ensembles(d)
    vote = e[(e["mode"] == "vote") & (e.fold_set == "wf3")]
    v = vote.groupby(["config_name", "seeds"]).val_excess_return.mean().groupby("config_name").mean()
    s["vote_mean"] = v
    s = s.sort_values("mean")
    flat = float(wf3_always_flat(results).mean())

    tags = {CANDIDATE: "  (candidate A)", "dqn_dueling_gamma0999_clip5_drop02_tech": "  (candidate B)"}

    def short(c):
        return (c.replace("dqn_dueling_gamma0999", "γ.999").replace("dqn_dueling", "dueling")
                .replace("dqn_", "").replace("_", " ")) + tags.get(c, "")

    y = np.arange(len(s))
    colors = [C_CAND if c == CANDIDATE else C_BASE if c == BASELINE
              else "#6c3fb5" if c == "dqn_dueling_gamma0999_clip5_drop02_tech" else C_OTHER for c in s.index]
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(s) + 1.6))
    ax.errorbar(100 * s["mean"], y, xerr=100 * s["std"], fmt="none", ecolor="#cccccc", lw=1, zorder=1)
    ax.scatter(100 * s["mean"], y, c=colors, s=40, zorder=3, label="single seeds: mean ± std")
    m = s["vote_mean"].notna()
    ax.scatter(100 * s.loc[m, "vote_mean"], y[m.to_numpy()], marker="D", facecolors="none",
               edgecolors=[c for c, k in zip(colors, m) if k], s=45, zorder=4, label="vote ensembles (mean of seed sets)")
    ax.axvline(100 * flat, color=C_FLAT, ls="--", lw=1.5, label=f"always flat ({100 * flat:+.1f}%)")
    ax.axvline(0, color=C_BH, ls=":", lw=2, label="buy & hold (0%)")
    ax.set_yticks(y, [short(c) for c in s.index], fontsize=10)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=9)
    ax.set(xlabel="wf3 val excess return vs market (%), final weights, mean over 3 folds",
           title=f"The whole search on wf3: {len(s)} configs vs always flat and buy & hold")
    fig.tight_layout()
    tab = (100 * s[["mean", "std", "vote_mean"]]).assign(seeds=s["count"]).rename(
        columns={"mean": "single_mean_%", "std": "single_std_%", "vote_mean": "vote_mean_%"})
    return _save(fig, out, "03_all_configs_wf3"), tab


def fig_cf3(out: Path = DEFAULT_OUT, results: Path = RESULTS):
    """The final confirmation (cf3): 10-seed vote ensembles of candidates A and B vs always flat, per fold."""
    d = load_experiments(results)
    e = _ensembles(d)
    c = e[e["path"].astype(str).str.contains("cf3") & (e["mode"] == "vote")]
    if c.empty:
        return None
    names = {CANDIDATE: "A: Dueling + γ 0.999", "dqn_dueling_gamma0999_clip5_drop02_tech": "B: + dropout + technical"}
    p = c.pivot_table(index="fold", columns="config_name", values="val_excess_return")
    flat = -c.groupby("fold").val_market_return.first()
    t = pd.DataFrame({"always flat": flat, **{names.get(k, k): p[k] for k in p.columns}})
    t.loc["mean"] = t.mean()
    t.index = [f"c{i}" if i != "mean" else "mean" for i in t.index]
    series = [("always flat", C_FLAT), (names[CANDIDATE], C_CAND), ("B: + dropout + technical", "#6c3fb5")]
    x = np.arange(len(t))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (k, colr) in enumerate(series):
        if k not in t:
            continue
        vals = 100 * t[k].to_numpy()
        ax.bar(x + (i - 1) * w, vals, w, color=colr, label=k)
        for xi, val in zip(x + (i - 1) * w, vals):
            ax.annotate(f"{val:+.0f}", (xi, val), xytext=(0, 3 if val >= 0 else -11), textcoords="offset points",
                        ha="center", fontsize=8)
    ax.axhline(0, color=C_TEXT, lw=1)
    ax.axvspan(len(t) - 1.5, len(t) - 0.5, color="#f2f2f2", zorder=0)
    ax.set_xticks(x, t.index)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    ax.set(ylabel="val excess return vs market (%)",
           title="Final confirmation on cf3 (10-seed vote ensembles): both candidates fail")
    fig.tight_layout()
    return _save(fig, out, "03_cf3"), 100 * t


BASELINE_FIGS = [fig_learning_curves, fig_equity_curves, fig_action_distribution, fig_best_vs_final, fig_baselines]
EXPERIMENT_FIGS = [fig_walkforward, fig_ensembles, fig_final_summary, fig_all_configs_wf3, fig_cf3,
                   fig_timeline, fig_eval]


def make_all(out: Path = DEFAULT_OUT) -> dict[str, tuple[Path, pd.DataFrame]]:
    res = {}
    for f in BASELINE_FIGS:
        res[f.__name__] = f(out)
    for g in experiment_groups():
        res[f"fig_experiment_group[{g}]"] = fig_experiment_group(g, out)
    for f in EXPERIMENT_FIGS:
        r = f(out)
        if r is not None:  # fig_cf3 / fig_eval draw nothing until their results exist
            res[f.__name__] = r
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    for name, (path, table) in make_all(a.out).items():
        print(f"\n== {name} -> {path}")
        print(table.round(2).to_string())


if __name__ == "__main__":
    main()
