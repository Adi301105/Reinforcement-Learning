"""Generate and execute analysis/01_data, 02_baseline and 03_experiments notebooks (issue #2).

    .venv/bin/python -m scripts.build_notebooks [--out-dir analysis] [--kernel python3]

Run from the repo root. The notebooks' cells are defined here, so the .ipynb files are reproducible:
edit this file, not the notebooks, then rerun. Each notebook is executed with nbclient (kernel
"python3", which jupyter_client maps to the running interpreter) and saved with its outputs; the code
cells call scripts.make_figures (02, 03) and scripts.data_figures (01), so this also rewrites
reports/figures/. Notebook 01 loads market data (data/ cache or Binance) before 2026-08-17 only.
"""
import argparse
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

SETUP = """# Run from the repo root or from analysis/: figures are rebuilt from committed results/ and runs/.
import os
from pathlib import Path
if Path.cwd().name == "analysis":
    os.chdir("..")
import pandas as pd
from IPython.display import Image, display
from scripts import make_figures as mf
pd.set_option("display.width", 200)
pd.set_option("display.precision", 2)
OUT = Path("reports/figures")"""

SETUP01 = """# Run from the repo root or from analysis/. Market data: data/ cache or Binance, never the eval period.
import os
from pathlib import Path
if Path.cwd().name == "analysis":
    os.chdir("..")
import pandas as pd
from IPython.display import Image, display
from scripts import data_figures as dfig
pd.set_option("display.width", 200)
pd.set_option("display.precision", 3)
OUT = Path("reports/figures")"""

nb01 = nbf.v4.new_notebook()
nb01.cells = [
    md("""# 01 — Data exploration: BTC/USDT hourly, train vs val

Issue #2, nice-to-have: price regimes in train vs val, return distribution, correlations between features — plus the train → val drift of the normalised features behind `data.clip` 5 (hypotheses.md W10).

- **Data:** validated hourly candles through `src.splits` (`_load_raw` for the 2-year price span, `get_splits` for the features), from the `data/` cache or Binance's public API.
- **Splits:** default train 2025-08-17 → 2026-06-17, val 2026-06-17 → 2026-08-17 (`configs/dqn_baseline.yaml`); wf3 val windows from `configs/folds/wf3.yaml`.
- **The eval period (from 2026-08-17) is never loaded or shown:** the script requests no eval split and asserts that every loaded frame ends before `EVAL_START`.
- Figures and tables come from `scripts/data_figures.py` (saved to `reports/figures/01_*.png`); the numbers quoted are printed by code."""),
    code(SETUP01),
    md("""## Price regimes

BTC close on a log scale over the two years before the eval period, with the default train / val split and the three wf3 val windows. Market return = last close / first close − 1 inside each period (the formula of `src.metrics`); volatility = std of hourly log returns × √8760; max drawdown = worst close vs its running peak inside the period."""),
    code("""path, regimes = dfig.fig_price_regimes(OUT)
display(Image(path))
display(regimes)
# Cross-check against the numbers recorded in results/hypotheses.md (W2 market context, W6 wf3 folds).
recorded = {"default train": -44.0, "default val": -4.3,
            "wf3 fold 1 val": 9.1, "wf3 fold 2 val": -12.4, "wf3 fold 3 val": -4.3}
for _, r in regimes.iterrows():
    ok = round(r["market_return_%"], 1) == recorded[r["period"]]
    print(f"{r['period']:>15}: market {r['market_return_%']:+.1f}% (hypotheses.md {recorded[r['period']]:+.1f}%: "
          f"{'match' if ok else 'MISMATCH'}), max drawdown {r['max_drawdown_%']:.1f}%, ann. vol {r['ann_vol_%']:.0f}%")"""),
    code("""tr, va = regimes.iloc[0], regimes.iloc[1]
wf = regimes[regimes.period.str.startswith("wf3")]
print(f"Train: {tr['market_return_%']:+.1f}% with a {tr['max_drawdown_%']:.1f}% drawdown, ann. vol {tr['ann_vol_%']:.0f}%.")
print(f"Val:   {va['market_return_%']:+.1f}% with a {va['max_drawdown_%']:.1f}% drawdown, ann. vol {va['ann_vol_%']:.0f}%.")
print(f"wf3 val windows: {', '.join(f'{x:+.1f}%' for x in wf['market_return_%'])} "
      f"({(wf['market_return_%'] > 0).sum()} rising, {(wf['market_return_%'] < 0).sum()} falling); fold 3 = the default val window.")"""),
    md("""This is the market context of W2 (short bias learned from a falling train market): the agent is trained on one long decline and selected on a single, calmer val window in which the market fell 4.3%. The wf3 windows (W6) add a rising and a sharper falling market."""),
    md("""## Return distribution

Hourly log returns of the default train and val splits, with a normal fit (same mean and std) for reference. For a normal distribution, 0.27% of hours would lie beyond 3σ."""),
    code("""path, dist = dfig.fig_return_distribution(OUT)
display(Image(path))
display(dist)
for _, r in dist.iterrows():
    print(f"{r['split']}: std {r['std_%']:.2f}%/h, skew {r['skew']:+.2f}, excess kurtosis {r['excess_kurtosis']:.1f}, "
          f"{r['share_abs_gt_3sd_%']:.2f}% of hours beyond 3σ "
          f"({r['share_abs_gt_3sd_%'] / dist.attrs['normal_share_abs_gt_3sd_%']:.1f}× the normal 0.27%)")"""),
    md("""## Rolling volatility

Std of hourly log returns over the last 168 h (one week), annualised; same shading as the price chart."""),
    code("""path, vol = dfig.fig_rolling_vol(OUT)
display(Image(path))
display(vol)
print(f"median weekly vol (annualised): train {vol['median_%'].iloc[0]:.0f}%, val {vol['median_%'].iloc[1]:.0f}%; "
      f"train range {vol['min_%'].iloc[0]:.0f}–{vol['max_%'].iloc[0]:.0f}%, val range {vol['min_%'].iloc[1]:.0f}–{vol['max_%'].iloc[1]:.0f}%")"""),
    md("""## Time of day and day of week (train only)

Does the hour of day (UTC) or the weekday carry information? This is what the `time` feature set (sin/cos of hour and weekday) lets the agent use. Mean bars show ± 2 standard errors."""),
    code("""path, seas = dfig.fig_seasonality(OUT)
display(Image(path))
for key in ("hour", "weekday"):
    t = seas[seas.by == key]
    sig = t[t.mean_bp.abs() > 2 * t.se_bp]
    hi, lo = t.loc[t["std_%"].idxmax()], t.loc[t["std_%"].idxmin()]
    print(f"by {key}: {len(sig)}/{len(t)} buckets with |mean| > 2 s.e. ({', '.join(map(str, sig.bucket)) or 'none'}), "
          f"about {0.0455 * len(t):.1f} expected by chance; vol highest at {hi.bucket} ({hi['std_%']:.2f}%), "
          f"lowest at {lo.bucket} ({lo['std_%']:.2f}%), ratio {hi['std_%'] / lo['std_%']:.1f}x")"""),
    md("""Compare the number of buckets whose mean is beyond 2 s.e. with the number expected by chance (printed above): the mean-return differences are weak evidence of a direction. The volatility ratio between buckets is the clearer pattern: time features can tell the agent *how much* the price tends to move, not *which way*."""),
    md("""## Feature correlations

Spearman correlation of the union of every feature set's columns (`default`, `returns_vol`, `technical`, `time`; 18 features, the 5 default columns counted once), on the default train split, before normalisation (rank-based, so the z-score does not change it)."""),
    code("""path, pairs = dfig.fig_feature_correlations(OUT)
display(Image(path))
strong = pairs[pairs.spearman.abs() >= 0.8]
display(strong)
print(f"{len(strong)} of {len(pairs)} pairs have |ρ| ≥ 0.8.")
rho_co = pairs[(pairs.feature_a == "close") & (pairs.feature_b == "open")].spearman.iloc[0]
print(f"feature_close vs feature_open: ρ = {rho_co:+.4f}")
px = dfig.price_span()
gap = (px["open"] / px["close"].shift() - 1).abs().dropna()
print(f"open vs previous close: identical in {100 * (gap == 0).mean():.0f}% of hours, max gap {100 * gap.max():.3f}%")"""),
    md("""`feature_close` (hourly return) and `feature_open` (open / close) are rank-identical to 4 decimals (Spearman ρ = −1.0000): each candle opens at, or within a tiny gap of, the previous close (printed above), so open / close ≈ 1 / (1 + return) and the two default features carry the same information. The other pairs above |ρ| 0.8 include `returns_vol` × `technical` pairs (RSI, close / SMA, multi-hour log returns), so those two sets partly overlap (the strong pairs are printed above)."""),
    md("""## Train → val drift and outliers of the normalised features

Default config normalisation (z-score fitted on train only, no clip), applied to val. On train the z-scores have mean 0 and std 1 by construction; the figure shows how far val moves from that, how often |z| > 5 (the `data.clip` 5 threshold of W10), and the largest |z| per split."""),
    code("""path, drift = dfig.fig_feature_drift(OUT)
display(Image(path))
display(drift)
top = drift.loc[drift.val_max_abs_z.idxmax()]
ttop = drift.loc[drift.train_max_abs_z.idxmax()]
print(f"largest |z|: val {top.val_max_abs_z:.1f} ({top.feature}), train {ttop.train_max_abs_z:.1f} ({ttop.feature})")
print(f"|z| > 5: train {drift.train_n_abs_gt5.sum()} values in {(drift.train_n_abs_gt5 > 0).sum()} features, "
      f"val {drift.val_n_abs_gt5.sum()} values in {(drift.val_n_abs_gt5 > 0).sum()} features: "
      f"{', '.join(drift.feature[drift.val_n_abs_gt5 > 0])}; at most {drift['val_share_abs_gt5_%'].max():.2f}% of val hours per feature")
print(f"val std of z < 1 for {(drift.val_std_z < 0.99).sum()} of {len(drift)} features; < 0.8:",
      ", ".join(drift.feature[drift.val_std_z < 0.8]))
print("|val mean of z| > 0.2:", ", ".join(f"{f} ({m:+.2f})" for f, m in zip(drift.feature, drift.val_mean_z) if abs(m) > 0.2))"""),
    md("""W10 reported z-scored val features reaching about 14σ on wf3 data; the default split's largest values are printed above. On val, a ±5 clip touches only the features listed, on a small share of hours; on train it touches more values (counts printed above), so it mainly bounds rare spikes. The non-time features are *narrower* on val than on train (val std of z below 1, count printed above), consistent with the calmer val market."""),
    md("""## Summary"""),
    code("""print(f"- Market: train {tr['market_return_%']:+.1f}% (drawdown {tr['max_drawdown_%']:.1f}%), val {va['market_return_%']:+.1f}%, "
      f"wf3 val windows {', '.join(f'{x:+.1f}%' for x in wf['market_return_%'])}; matches hypotheses.md: "
      f"{all(round(r['market_return_%'], 1) == recorded[r['period']] for _, r in regimes.iterrows())}.")
print(f"- Hourly returns are fat-tailed: excess kurtosis {dist['excess_kurtosis'].iloc[0]:.1f} (train), "
      f"{dist['excess_kurtosis'].iloc[1]:.1f} (val).")
print(f"- Val is calmer: median weekly vol {vol['median_%'].iloc[1]:.0f}% vs {vol['median_%'].iloc[0]:.0f}% on train.")
print(f"- {len(strong)} feature pairs have |ρ| ≥ 0.8; feature_close / feature_open: ρ = {rho_co:+.2f}.")
print(f"- Largest val |z|: {top.val_max_abs_z:.1f} ({top.feature}); the ±5 clip touches at most "
      f"{drift['val_share_abs_gt5_%'].max():.2f}% of val hours per feature.")"""),
]

nb02 = nbf.v4.new_notebook()
nb02.cells = [
    md("""# 02 — Baseline: vanilla DQN (`dqn_baseline`)

Issue #2, *Experiment log and analysis*: learning curves (mean ± std across seeds), val equity curves against buy & hold, action distribution, and the baseline weakness analysis.

- **Config:** `configs/dqn_baseline.yaml` — notebook features, `log_return` reward, positions `[-1, 0, 0.5, 1, 2]`, 300k steps, val eval every 10k steps, seeds 0–4.
- **Data:** train 2025-08-17 → 2026-06-17, val 2026-06-17 → 2026-08-17. **The eval period (2026-08-17 → 2026-09-17) is not used here.**
- Every figure is produced by `scripts/make_figures.py` from committed files (`runs/dqn_baseline/seed*/`, `results/`) and saved to `reports/figures/`. All returns are **excess return vs the market (buy & hold), in %**."""),
    code(SETUP),
    md("""## Non-RL baselines (reference lines)

From `results/baselines_trainval.csv` (mean over 5 seeds). Always flat's val excess equals minus the val market return."""),
    code("""b = mf.load_baselines()
b.assign(**{c: 100 * b[c] for c in ["portfolio_return", "market_return", "excess_return"]})"""),
    md("""## Learning curves

Val excess return of every 10k-step evaluation, per seed (thin) and mean ± std over the 5 seeds; right panel: mean Q value of the training batches."""),
    code("""path, lc = mf.fig_learning_curves(OUT)
display(Image(path))
print(f"evals per seed: {len(lc)}; mean over seeds at the last eval: {lc['val_excess_mean_%'].iloc[-1]:+.1f}%")
print(f"largest jump of the seed-mean between consecutive evals: {lc['val_excess_mean_%'].diff().abs().max():.1f} pp")"""),
    md("""The val curve does not converge: the seed mean jumps by up to about 21 points between consecutive evaluations (printed above), and the band stays wide until the end of training, while the mean Q value is smooth. The training signal is stable; what the policy does on val is not."""),
    md("""## Val equity curves (best checkpoint per seed)

The best checkpoint is the one with the highest val excess among the 30 evaluations, so these curves are **selected on the same window they are drawn on** (W1)."""),
    code("""path, eq = mf.fig_equity_curves(OUT)
display(Image(path))
eq"""),
    md("""## Action distribution on val"""),
    code("""path, act = mf.fig_action_distribution(OUT)
display(Image(path))
act"""),
    md("""Seeds 0–2 are mostly short at their best checkpoint, seeds 3–4 mostly long: the short bias of W2 is real but seed-specific (hypotheses.md, W2 update with 5 seeds). The final weights of the same seeds hold quite different mixes."""),
    md("""## The bar to clear: non-RL baselines vs the baseline DQN

Excess return vs the market on train and val (`results/baselines_trainval.csv`), and the baseline DQN's best checkpoint and final weights on val (5 seeds)."""),
    code("""path, bars = mf.fig_baselines(OUT)
display(Image(path))
bars"""),
    md("""In a falling market always flat is the strongest simple strategy (+44.0% train, +4.3% val). The MA crossover's +21.0% train excess turns into −4.6% on val. The baseline DQN's final weights (+5.4%) are close to always flat; only its best checkpoint, picked on the same window, looks much better."""),
    md("""## Baseline weakness analysis

Full text with the evidence: `results/hypotheses.md`, W1–W5. The figure below is the compact evidence for **W1 (noisy best-of-30 selection)** and **W4 (drift between best and final weights)**."""),
    code("""path, bf = mf.fig_best_vs_final(OUT)
display(Image(path))
display(bf)
ref = mf._val_ref()
print(f"best checkpoint: {bf['best_val_excess_%'].mean():+.1f} ± {bf['best_val_excess_%'].std():.1f}%  |  "
      f"final weights: {bf['final_val_excess_%'].mean():+.1f} ± {bf['final_val_excess_%'].std():.1f}%  |  "
      f"always flat: {100 * ref['always_flat']:+.1f}%  |  buy & hold: {100 * ref['buy_and_hold']:+.1f}%")"""),
    md("""| | Weakness (hypotheses.md) | Evidence in this notebook | Experiment that tested it (03) |
|---|---|---|---|
| W1 | Best-of-30 selection on val is optimistic | best +22.3 ± 3.3% vs final +5.4 ± 7.9% (printed above) | select checkpoint by val Sharpe (wf3) |
| W2 | Short bias learned from a falling train market (−44% over train) | action distribution: seeds 0–2 mostly short | positions [0, 1], longer history |
| W3 | Overtrading | 278–1,039 trades over 1,464 val hours (table above) | — (lr 1e-3 and dropout cut trades as a side effect) |
| W4 | Instability / drift best → final | final weights lose most of the best checkpoint's edge | Double DQN, Dueling, γ / lr sweep |
| W5 | Memorisation of the one-year train path | train Sharpe 7–12 vs val ≈ 0–2.9 (hypotheses.md) | steps, history, episodes, W9 regularisation |

**Reading:** on the single val window the baseline's final weights (+5.4%) only roughly match always flat (+4.3%); its apparent +22% edge exists only at checkpoints picked on that same window. W6 (walk-forward) later shows that even the single-window ranking of configs does not survive — see `03_experiments.ipynb`."""),
]

nb03 = nbf.v4.new_notebook()
nb03.cells = [
    md("""# 03 — Experiments: one change at a time vs the parent

Issue #2: one comparison table and one plot per experiment group against the parent, **failed experiments included**, the walk-forward and ensemble analysis, and a final summary chart (final agent vs baseline vs non-RL baselines).

- **Unit:** final weights, val excess return vs the market (%), paired with the parent on the same (fold, seed).
- **Two validation set-ups** (hypotheses.md W6): the *single* val window 2026-06-17 → 08-17 (5 seeds) and the walk-forward *wf3* folds (val 2026-02-17 → 04-17, 04-17 → 06-17, 06-17 → 08-17; each trains on the year before; 5 or 15 seeds).
- Sources: `results/experiments.csv` (from `scripts/collect_results.py`), `results/w8_common_span.csv`, `results/walkforward_wf3.csv`, `results/baselines_trainval.csv`. **The eval period is not used.**"""),
    code(SETUP),
    md("""## Aggregate table (all configs)

`results/experiments_agg.csv`: mean ± std per config, and Δ vs the parent (paired mean, number of pairs, pairs where the child beats the parent)."""),
    code("""agg = pd.read_csv("results/experiments_agg.csv")
cols = ["fold_set", "config_name", "parent", "group", "change", "n_runs",
        "final_val_excess_return_mean", "final_val_excess_return_std",
        "delta_final_val_excess_return_mean", "delta_final_val_excess_return_n_beat",
        "delta_final_val_excess_return_n_pairs", "final_val_n_trades_mean", "final_sharpe_gap_mean"]
t = agg[cols].copy()
for c in ["final_val_excess_return_mean", "final_val_excess_return_std", "delta_final_val_excess_return_mean"]:
    t[c] = 100 * t[c]
t"""),
    md("""## Experiment groups

One figure per `group`: every child against its own parent. Grey points are single (fold, seed) pairs, the diamond is the paired mean, the right-hand label gives the number of pairs where the child beats the parent and the verdict recorded in hypotheses.md where there is one. W8's observation-window children are compared on the **common val span** (pre-declared measurement amendment), every other child on the full span."""),
    code("""groups = mf.experiment_groups()
group_tables = {}
for g in groups:
    path, tab = mf.fig_experiment_group(g, OUT)
    group_tables[g] = tab
    print(f"### group: {g}")
    display(Image(path))
    display(tab)"""),
    md("""**What the groups say** (numbers from the tables above; verdicts from hypotheses.md):

- **algo** — Double DQN loses to the baseline on every seed (0/5, W4 not supported). Dueling wins 5/5 on the single window but only 3/15 under wf3: the single-window ranking does not survive walk-forward (W6).
- **hparam** — on the single window no child beats `dqn_dueling` on average; lr 3e-4 and γ 0.95 lose on every seed. Under wf3, γ 0.999 (10/15) and lr 1e-3 (11/15) beat `dqn_dueling`; weight decay 1e-4 is an exact no-op (45 ties).
- **training** — random sub-episodes (168 h, 720 h) lose on every seed; longer history and 100k steps do not help on the single window. Under wf3, positions [0, 1] beats `dqn_dueling` in 13/15 pairs; selecting by Sharpe leaves the final weights unchanged (0/15 = ties).
- **features** (W10) — `returns_vol` and `technical` are *worse* than the clipped parent without dropout; with dropout, `technical` and `time` are *better*. Only `time` is supported by the pre-declared rule (better once, worse never), and no config clears the candidacy bar (`results/w10_features.md`).
- **reward** (W11) — all three rewards (excess log return, trade penalty, drawdown penalty) are *inconclusive* against the plain log return: not supported (`results/w11_rewards.md`).
- **arch** — observation windows (W8) are rejected: 15/45 and 16/45 pairs on the common span. Smaller networks lose (19/45). Dropout 0.2 is the only child better than its parent on single seeds (28/45) but fails the vote-ensemble criterion, so W9 calls it *memorisation only*."""),
    md("""## Walk-forward summary (wf3)

Final-weight val excess per config, per fold (points = seeds, diamond = mean), against always flat for that fold (dashed) and buy & hold (dotted, 0)."""),
    code("""path, wf = mf.fig_walkforward(OUT)
display(Image(path))
flat = mf.wf3_always_flat()
print("always flat per fold (%):", (100 * flat).round(1).to_dict(), f"mean {100 * flat.mean():+.1f}%")
wf"""),
    md("""The folds disagree: always flat ranges from −9.1% (fold 1, market up) to +12.4% (fold 2, market down). No config's mean is above always flat in all three folds, and the seed spread inside every config is larger than the gaps between configs. Only dropout 0.2 has a positive mean over all folds × seeds, and it is below always flat's fold mean (+2.5%)."""),
    md("""## Ensembles vs single seeds (W7)

Fold-mean excess (mean over the 3 wf3 folds) of each single seed and of the 5- and 10-seed ensembles of final weights, mean-Q and majority vote. Disjoint seed sets: s0-4, s5-9, s10-14; s5-14 is the 10-seed ensemble."""),
    code("""path, ens = mf.fig_ensembles(OUT)
display(Image(path))
ens"""),
    md("""- **`dqn_baseline`**: the +17.0% mean-Q ensemble of seeds 0–4 does not replicate: the disjoint seed sets give −11.4% and −14.9%, and the 10-seed ensemble −20.0% (W7 not supported for the baseline).
- **Dueling + γ 0.999**: all four vote ensembles are above always flat's fold mean (+2.5%): +5.0 / +11.1 / +9.2 / +6.0%, while its single seeds average −1.9%. This is why it is the **current leading candidate** (hypotheses.md, final-confirmation protocol) — still only modestly above always flat.
- **Dropout 0.2** (W9): its vote ensembles are +4.0 / +17.8 / +1.3 / +4.5%, higher than the parent in only 1 of 4 seed sets."""),
    md("""## The whole search on wf3

Every config's final-weight val excess on wf3 (mean over the 3 folds): the dot is the mean ± std of its single seeds, the diamond the mean of its vote ensembles (where they exist). Candidate A is orange, candidate B purple, the baseline blue."""),
    code("""path, search = mf.fig_all_configs_wf3(OUT)
display(Image(path))
search.sort_values("single_mean_%", ascending=False)"""),
    md("""## Final summary

`dqn_baseline` vs the final agent's config (Dueling + γ 0.999, vote ensemble of final weights) vs the non-RL baselines. Left: single val window (non-RL baselines from `results/baselines_trainval.csv`). Middle: wf3 fold mean (random and MA crossover were not run on wf3). Right: the eval slot, filled **only** because the single final evaluation (`src.run_eval`) has completed: `eval/eval_log.json` with status *complete* plus `evaluation_results.csv`, `baseline_buy_and_hold.csv` and `baseline_always_flat.csv` (mean ± std of `excess_return` over the episodes)."""),
    code("""path, summary = mf.fig_final_summary(OUT)
display(Image(path))
summary"""),
    md("""## Data windows

Every window used: the contract split, the wf3 folds (all selection) and the cf3 folds (one confirmation run), each fold training on the year before its val window (`configs/folds/*.yaml`)."""),
    code("""path, windows = mf.fig_timeline(OUT)
display(Image(path))
windows"""),
    md("""## Final confirmation (cf3)

The two pre-declared candidates, 10-seed vote ensembles of final weights (seeds 0–9), on the three cf3 windows, against always flat (= −market). Decision rule (hypotheses.md, fixed before the run): mean excess above always flat **and** positive in at least 2 of 3 folds."""),
    code("""path, cf3 = mf.fig_cf3(OUT)
display(Image(path))
cf3.round(1)"""),
    md("""Both fail: A has a mean of −2.5% against always flat's +16.1% and is positive in 1 of 3 folds; B has −19.7% and 0 of 3 (`results/cf3_confirmation.md`). By the protocol's fallback, A is the final agent, submitted as **unconfirmed**."""),
    md("""## Eval (run once)

The final agent (A, 10-seed vote) on the eval month 2026-08-17 → 09-17, from the files `src.run_eval` wrote, against buy & hold and always flat."""),
    code("""res = mf.fig_eval(OUT)
if res is None:
    print("eval: not complete")
else:
    path, ev = res
    display(Image(path))
    display(ev.round(2))"""),
    md("""**Conclusions:**

- No configuration's single seeds reliably beat always flat on wf3; the spread across seeds (std of final val excess per config: about 7.5–21 points on wf3, 4–25 on the single window) is as large as any effect we measured.
- The final agent's config had the most consistent vote ensembles on wf3 (+7.8%, mean of 4 seed sets, vs +2.5% for always flat), but that was selection on a heavily reused fold set: on the untouched cf3 windows it failed the pre-declared rule.
- On the eval month BTC rose 21.1%. The agent made +8.1%: 8 points better than always flat, 13 points behind buy & hold (`results/hypotheses.md`, "Final result")."""),
]

META = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}}
NOTEBOOKS = {"01_data": nb01, "02_baseline": nb02, "03_experiments": nb03}


def build_and_execute(out_dir: Path = Path("analysis"), kernel: str = "python3", timeout: int = 600) -> None:
    """Write every notebook, execute them top to bottom (cwd = repo root) and save the outputs.

    Executing them also rewrites reports/figures/ through scripts.make_figures and scripts.data_figures.
    Raises nbclient's CellExecutionError if any cell fails.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        nb.metadata.update(META)
        t = time.time()
        NotebookClient(nb, kernel_name=kernel, timeout=timeout,
                       resources={"metadata": {"path": str(Path.cwd())}}).execute()
        path = out_dir / f"{name}.ipynb"
        nbf.write(nb, path)
        n_code = sum(c.cell_type == "code" for c in nb.cells)
        n_err = sum(o.output_type == "error" for c in nb.cells if c.cell_type == "code" for o in c.outputs)
        print(f"{path}: executed {n_code} code cells, errors={n_err}, {time.time() - t:.1f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path("analysis"))
    ap.add_argument("--kernel", default="python3")
    a = ap.parse_args(argv)
    build_and_execute(a.out_dir, a.kernel)


if __name__ == "__main__":
    main()
