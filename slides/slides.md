---
theme: seriph
title: DQN trading agent on BTC/USDT 1h
info: 10-minute talk, issue #2. Every number comes from a file in the repo (see the speaker notes).
class: text-center
highlighter: shiki
transition: fade
mdc: true
colorSchema: light
layout: center
---

# Can a DQN agent beat the market on BTC/USDT 1h?

Ryan Ebanda · Adrian Ravas

Reinforcement Learning · gym-trading-env

<!--
[0:10] Ryan. One sentence: we trained a DQN agent to trade BTC hourly. The question is whether it beats buy & hold and simply staying out of the market. Then we tell you how we tested that honestly.
source: README.md, issue #2
-->

---

# The problem: trade Bitcoin every hour

<div class="grid grid-cols-[3fr_2fr] gap-6 items-center mt-2">
<div>
<img src="/diagrams/env_loop.svg" class="w-full" />
</div>
<div class="text-left">

**Goal:** earn more than two simple strategies

- **buy & hold**
- **always flat** (stay out)

<div class="mt-6 text-sm">

| | Period | Market |
|---|---|---|
| train | 2025-08 → 2026-06 | **−44.0%** |
| val | 2026-06 → 2026-08 | **−4.3%** |
| eval | 2026-08 → 2026-09 | run **once** |

</div>
</div>
</div>

<!--
[0:40] Ryan. The problem: can a reinforcement learning agent trade Bitcoin hourly and do better than two simple strategies, buying and holding, or doing nothing? Read the loop: every hour the agent picks one of five positions, pays a fee when it changes position, and gets the hourly log return as reward plus the next observation. Train, val and eval are fixed dates; the eval month is used exactly once. The train market fell 44%, so the agent learns in a falling market.
source: issue #2 (interface contract: periods, positions, fees, reward); results/baselines_trainval.md (market −44.0% train, −4.3% val); results/hypotheses.md W8 (observation = 5 features + 2 position features)
-->

---

# The data: one falling year to learn from

<img src="/figures/01_price_regimes.png" class="h-95 mx-auto" />

<!--
[0:30] Ryan. Train is one year of mostly falling prices, 7 of 11 months down, with a −52.9% peak-to-trough. Val is short and mildly down. The grey dashed windows are the three walk-forward val windows we use later. Everything that follows has to be read against this regime change.
source: results/hypotheses.md (market context: 7 of 11 months down, peak-to-trough −52.9%); reports/figures/01_price_regimes.png
-->

---

# Why DQN

<img src="/diagrams/dqn.svg" class="w-full mt-2" />

<div class="grid grid-cols-3 gap-4 mt-2 text-base">
<div><b>Discrete actions</b><br/>5 positions, one Q-value each</div>
<div><b>Replay buffer</b><br/>reuses every hour of one long year</div>
<div><b>Variants</b><br/>Double DQN, Dueling head</div>
</div>

<!--
[0:35] Adrian. The network reads the 7 inputs and outputs one Q-value per position, so a small discrete action set fits DQN naturally; the replay buffer lets us reuse one year of hourly data many times. We tested Double DQN against Q overestimation and the Dueling head in orange, which splits the value of the state from the advantage of each position. From the start we report both the best checkpoint and the final weights, over several seeds.
source: configs/dqn_baseline.yaml (hidden [128, 128], 5 positions); results/hypotheses.md (baseline: 300k steps, val eval every 10k steps; W8: 5 features + 2 position features)
-->

---

# Baselines: the bar to clear

<img src="/figures/02_baselines.png" class="h-100 mx-auto" />

<!--
[0:40] Ryan. Light bars are train, dark bars val, all as excess return over buy & hold. The honest bar is not zero: in a falling market, doing nothing beats buy & hold, by 44% on train and 4.3% on val. The MA crossover earns +21% on train but −4.6% on val, so even a classic rule doesn't transfer. The baseline DQN: +22.3% at its best checkpoint, but only +5.4% with its final weights, barely above flat.
source: reports/figures/02_baselines.png; results/baselines_trainval.md (always flat +44.0% / +4.3%, MA crossover +21.0% / −4.6%, random −28.4% / −10.2%); results/hypotheses.md "Algorithm" table (dqn_baseline best +22.3 ± 3.3%, final +5.4 ± 7.9%)
-->

---

# W1 / W4: the best checkpoint flatters

<img src="/figures/02_best_vs_final.png" class="h-95 mx-auto" />

<!--
[0:35] Adrian. The best checkpoint gets +22.3% val excess, but it is the maximum of 30 noisy evals on the same window used to pick it. The final weights keep only +5.4%. That is W1, noisy selection, and W4, drift between best and final. From here on we judge configs on final weights.
source: results/hypotheses.md "Algorithm" table (best +22.3 ± 3.3%, final +5.4 ± 7.9%); W1, W4; reports/figures/02_best_vs_final.png
-->

---

# Five weaknesses of the baseline

<div class="grid grid-cols-[2fr_3fr] gap-4 items-center">
<div class="text-left text-base">

- **W1** noisy best-of-30 selection
- **W2** short bias: 3 of 5 seeds short on **66-89%** of val steps
- **W3** overtrading: **278-879** trades in 1,464 h
- **W4** best → final drift: Sharpe 2.64 → 0.03
- **W5** memorises: train Sharpe **7-12** vs val ≈ 0-2.9

</div>
<div>
<img src="/figures/02_action_distribution.png" class="w-full" />
</div>
</div>

<!--
[0:40] Ryan. Five weaknesses from the baseline analysis. The chart shows W2: red is the short position, and three of the five seeds sit there most of the time, because they learned in a falling market. It trades hundreds of times, and it reaches train Sharpe 7 to 12 by memorising one 7,296-hour path, about 41 times over. Each weakness became one hypothesis with one change.
source: results/hypotheses.md W1-W5, the 3-seed table at the top (+23.0% / +4.5%, Sharpe 2.64 / 0.03) and the W2 5-seed update (84 / 89 / 66 / 11 / 33% short); reports/figures/02_action_distribution.png
-->

---

# One change at a time: mostly no

<img src="/figures/03_group_hparam.png" class="h-90 mx-auto" />

- Double DQN: worse on every seed (−2.7%) · Dueling: +12.1% on one window
- 13 one-change experiments vs Dueling: **none beats it**; differences sit inside seed noise

<!--
[0:35] Adrian. Double DQN was worse on final weights for every seed. Dueling looked best on the single window at +12.1%. Then 13 one-change experiments: longer history, sub-episodes, fewer steps, gammas, learning rates. Each grey dot is one seed's difference to its parent, and most straddle zero: within the ±10 points of seed noise.
source: results/hypotheses.md "Algorithm" and "W5 and hyperparameters" tables; reports/figures/03_group_hparam.png
-->

---

# W6: one val window is too noisy → walk-forward

<img src="/figures/01_timeline.png" class="w-full" />

- Same val window, 2 more months of training: Dueling **+12.1% → −14.8%**
- Selection now on **wf3** (grey), one confirmation on **cf3** (purple), one eval (red)

<!--
[0:45] Adrian. This is every data window we used. The single-window winner collapsed: Dueling went from +12.1% to −14.8% on the same window with just two more months of training. So we moved to three walk-forward folds, in grey, each trained on the year before, with markets of +9.1%, −12.4% and −4.3%. We kept three earlier windows, in purple, untouched for one final confirmation, and the red eval month for the very end.
source: results/hypotheses.md W6 and "Final-confirmation protocol"; results/walkforward_wf3.md; configs/folds/wf3.yaml, configs/folds/cf3.yaml; reports/figures/01_timeline.png
-->

---

# W7: seed ensembles, partly

<img src="/figures/03_ensembles.png" class="h-80 mx-auto" />

- Baseline's +17% ensemble was **luck**: new seed sets give −11.4% / −14.9%
- Dueling + γ 0.999, **vote** ensembles: **+5.0 / +11.1 / +9.2 / +6.0%** vs always flat +2.5%

<!--
[0:40] Adrian. The baseline's first ensemble looked great, but two disjoint seed sets were negative, so it was a lucky draw. Dueling with gamma 0.999 and a majority vote is the one variant that holds across all four seed sets. It is our leading candidate, though only modestly above always flat.
source: results/hypotheses.md W7; results/ensembles_wf3.md; reports/figures/03_ensembles.png
-->

---

# W8-W11: the whole search on wf3

<div class="grid grid-cols-[3fr_2fr] gap-4 items-center">
<div>
<img src="/figures/03_all_configs_wf3.png" class="h-105 mx-auto" />
</div>
<div class="text-left text-sm">

**W8** last 24 / 72 h as input: **rejected**, more trades, more memorising

**W9** smaller net / dropout / fewer steps: **not supported**; dropout cuts trades 603 → 74

**W10** compact features + clip ±5: **supported via `time` only**, no candidate

**W11** excess / trade / drawdown rewards: **not supported**

<div class="mt-4 opacity-70">Two default features have ρ = −1: the agent sees 4 inputs, not 5</div>
</div>
</div>

<!--
[0:40] Ryan. Each row is one config, dot is the mean of its single seeds, diamond its vote ensembles, against always flat, the dashed line. Most dots sit left of it. History windows made the agent memorise more and trade more; regularisation reduced memorisation without improving val; compact features passed only through the time features; no alternative reward beat the plain log return. Dropout plus technical features, candidate B, had the best wf3 results, so it was declared as an extra candidate.
source: reports/figures/03_all_configs_wf3.png; results/hypotheses.md W8-W11; results/w8_common_span.md; results/w9_regularisation.md; results/w10_features.md; results/w11_rewards.md; issue #2 comment 2026-12-02 (ρ = −1.0000)
-->

---

# Confirmation on cf3: both candidates fail

<img src="/figures/03_cf3.png" class="w-full" />

Rule fixed in advance: beat always flat on average **and** be positive in ≥ 2 of 3 windows. Final agent = **A, unconfirmed**.

<!--
[0:40] Adrian. On wf3 our candidate's vote ensembles averaged +7.8% against +2.5% for always flat, but it was selected on those folds. So we fixed a pass rule, then ran it once on the three purple windows. Both candidates failed: the market fell 16% on average there, so always flat, the dark bars, was a very high bar, and A was positive in only one window. By the protocol, A became the final agent, flagged as unconfirmed. Nothing was re-tuned after this.
source: reports/figures/03_cf3.png; results/cf3_confirmation.md (A −2.5% mean, 1/3 positive; B −19.7%, 0/3; always flat +16.1%); results/hypotheses.md "Final result"; reports/figures/03_final_summary.png (wf3 +7.8%)
-->

---

# Eval month: profit, but behind buy & hold

<img src="/figures/03_eval.png" class="w-full" />

Excess vs buy & hold: **−13.0%** · short 56% of the time, 2× long 40%, ~313 trades

<!--
[0:40] Adrian. The eval month, run exactly once. BTC rose 21%. The agent made 8.1%: it beat staying flat by 8 points, but it lagged buy & hold by 13. It was short 56% of the time and two-times long 40%, about 313 trades. A policy learned in a falling year gave up most of a rising month.
source: reports/figures/03_eval.png; results/hypotheses.md "Final result" (+8.1%, −13.0%, short 56%, 2× long 40%, ~313 trades); eval/eval_log.json (status complete); eval/evaluation_results.csv
-->

---

# Conclusions and limitations

<div class="grid grid-cols-3 gap-4 mt-6">
<div class="p-4 rounded-lg bg-orange-50 border border-orange-300">
<div class="text-3xl font-bold text-orange-600">No edge</div>
<div class="mt-2 text-sm">Failed cf3; on eval +8.1% but 13 pts behind buy & hold</div>
</div>
<div class="p-4 rounded-lg bg-blue-50 border border-blue-300">
<div class="text-3xl font-bold text-blue-600">±14-19 pp</div>
<div class="mt-2 text-sm">between seeds of one config: one seed or one window can't rank anything</div>
</div>
<div class="p-4 rounded-lg bg-gray-50 border border-gray-300">
<div class="text-3xl font-bold text-gray-700">Regime</div>
<div class="mt-2 text-sm">sets the bar: flat in falling markets, buy & hold in rising ones</div>
</div>
</div>

<div class="mt-8 text-left text-base">

- **Less memorisation ≠ more signal** with these features; the best checkpoint overstates skill
- **Limits:** cf3 held out from selection, not unseen · many comparisons on wf3 · one asset · one-month eval

</div>

<!--
[0:40] Ryan. Bottom line: we did not find a robust edge. The agent failed its confirmation and, in a rising eval month, it made money but trailed buy & hold. Seeds of the same config differ by 14 to 19 points, so never trust one seed or one window, and the right benchmark depends on the regime. Regularising alone doesn't create an edge. Limits: cf3 months were in earlier training data, we compared many configs on wf3, it's one asset and the eval is one month. Thank you.
source: results/hypotheses.md "Final result", W6 (±14-19 points), W7 conclusion, W9 interpretation, final-confirmation protocol caveat
-->

---
layout: center
class: text-center
---

# Thank you! Questions?

Backup slides follow

<!--
[0:00] End. Main-slide times sum to 8:30; ~1:30 buffer for handover and pauses (10:00 total).
-->

---
layout: section
---

# Backup

<!-- [backup] -->

---

# B1. Data pipeline and leakage rules

- `load_ohlcv` → validated hourly candles, dated cache
- Features are **causal** (past-only windows); tested by truncation at random t
- Normaliser fitted on **train only**, applied to val / eval
- `get_splits` returns eval only with `include_eval=True`; no splits overlap
- One filled hour (2023-03-24 13:00 UTC, Binance outage) in the 4-year history

<!-- source: issue #2 hard rules and tasks; results/hypotheses.md footnote ¹ -->

---

# B2. Returns: train vs val

<img src="/figures/01_return_distribution.png" class="h-100 mx-auto" />

<!-- source: reports/figures/01_return_distribution.png (analysis/01_data.ipynb) -->

---

# B3. Volatility regimes

<img src="/figures/01_rolling_vol.png" class="h-100 mx-auto" />

<!-- source: reports/figures/01_rolling_vol.png (analysis/01_data.ipynb) -->

---

# B4. Feature sets and clip

<img src="/figures/01_feature_drift.png" class="h-75 mx-auto" />

- `default` (5) + `returns_vol` (10) / `technical` (9) / `time` (9)
- Max |z|: 13.9 on val, 26.8 on train · beyond ±5: 240 values train vs 22 val

<!-- source: results/hypotheses.md W10 (feature counts); issue #2 comment 2026-12-02 17:06 (13.9, 26.8, 240 vs 22) -->

---

# B5. Feature correlations

<img src="/figures/01_feature_correlations.png" class="h-95 mx-auto" />

<!-- source: reports/figures/01_feature_correlations.png; feature_close vs feature_open ρ = −1.0000 (issue #2 comment) -->

---

# B6. Baseline learning curves

<img src="/figures/02_learning_curves.png" class="h-100 mx-auto" />

<!-- source: reports/figures/02_learning_curves.png (analysis/02_baseline.ipynb) -->

---

# B7. Baseline equity curves on val

<img src="/figures/02_equity_curves.png" class="h-100 mx-auto" />

<!-- source: reports/figures/02_equity_curves.png (analysis/02_baseline.ipynb) -->

---

# B8. W10: feature sets, each vs its parent

<img src="/figures/03_group_features.png" class="h-105 mx-auto" />

<!-- source: reports/figures/03_group_features.png; results/w10_features.md -->

---

# B9. W11: rewards vs log return

<img src="/figures/03_group_reward.png" class="h-90 mx-auto" />

`excess_log_return` (targets W2) · `log_return_trade_penalty` (W3) · `log_return_drawdown_penalty`: all **inconclusive**

<!-- source: reports/figures/03_group_reward.png; results/w11_rewards.md -->

---

# B10. Walk-forward per fold

<img src="/figures/03_walkforward.png" class="h-100 mx-auto" />

<!-- source: reports/figures/03_walkforward.png; results/walkforward_wf3.md -->

---

# B11. Summary across windows

<img src="/figures/03_final_summary.png" class="w-full" />

<!-- source: reports/figures/03_final_summary.png (single window, wf3, eval) -->

---

# B12. Metrics definitions

- **Excess return** = portfolio return − market (buy & hold) return
- **Always-flat excess** = −market return
- **Sharpe** = hourly returns, annualised with √8760
- **Max drawdown**, **n_trades**, **time in market**, **action distribution**

<!-- source: issue #2 interface contract (compute_metrics); results/ensembles_wf3.md header -->

---

# B13. Seed variance

- Baseline, 15 seeds: **−6.2 ± 10.1%** fold-mean excess; s0-4 +0.8%, s5-9 −11.8%, s10-14 −7.6%
- Disjoint 5-seed ensembles of the baseline differ by 23-32 pp per fold (mean-Q)
- Dueling + γ 0.999 single seeds: −1.9 ± 8.9%

<!-- source: results/ensembles_wf3.md; results/hypotheses.md W7 -->

---
zoom: 0.68
---

# B14. Full hypothesis list

| | Verdict |
|---|---|
| W1 select on Sharpe | final weights unchanged |
| W2 short bias | partly explained by train drift; excess reward inconclusive (W11) |
| W3 overtrading | trade-penalty reward inconclusive (W11); lr 1e-3 / dropout trade less |
| W4 Double DQN | not supported (0/5 seeds) |
| W5 memorisation | gap shrinks, val doesn't improve |
| W6 walk-forward | confirmed |
| W7 seed ensembles | partly (Dueling + γ 0.999, vote) |
| W8 observation windows | rejected |
| W9 regularisation | not supported |
| W10 compact features + clip | supported via `time`; no candidate |
| W11 rewards | not supported |
| cf3 confirmation | A and B fail; A submitted unconfirmed |

<!-- source: results/hypotheses.md W1-W11, "Final result", results/cf3_confirmation.md and "Results so far"; results/walkforward_wf3.md (selsharpe identical final weights) -->

---

# B15. Confirmation protocol (cf3)

| Fold | Train | Val |
|---|---|---|
| c1 | 2024-08-17 → 2025-08-17 | 2025-08-17 → 2025-10-17 |
| c2 | 2024-10-17 → 2025-10-17 | 2025-10-17 → 2025-12-17 |
| c3 | 2024-12-17 → 2025-12-17 | 2025-12-17 → 2026-02-17 |

Pass = mean excess > always flat **and** excess > 0 in ≥ 2/3 folds. ≤ 3 candidates, fixed before the run.

<!-- source: results/hypotheses.md "Final-confirmation protocol" -->
