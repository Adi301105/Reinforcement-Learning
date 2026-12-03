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
layout: two-cols
---

# The problem

<div class="text-xl mt-4 mb-4 text-black"><b>Goal:</b> an RL agent that trades Bitcoin every hour and earns <b>more than simple strategies</b>: buy & hold, or staying out of the market.</div>

- **Each hour** the agent picks a position: short, flat, half, long or 2× long
- **It pays** 0.01% per trade + borrow interest
- **It is rewarded** with the hourly log return of its portfolio
- **It sees** the last candle (5 features) + its own position
- **Success** = beat both simple strategies on the eval month

::right::

| Split | Period | Market |
|---|---|---|
| train | 2025-08-17 → 2026-06-17 | **−44.0%** |
| val | 2026-06-17 → 2026-08-17 | **−4.3%** |
| eval | 2026-08-17 → 2026-09-17 | run **once** at the end |

<!--
[0:40] Ryan. The problem: can a reinforcement learning agent trade Bitcoin hourly and do better than two simple strategies, buying and holding, or doing nothing? Every hour it picks one of five positions; it pays a fee when it changes position and is rewarded with the hourly log return. Train, val and eval are fixed dates; the eval month has never been looked at and is used exactly once. Note the train market fell 44%, so the agent learns in a falling market.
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

- **Discrete actions:** 5 positions → one Q-value per position
- **Off-policy replay:** reuses every hour of one long episode many times
- **Variants tested:** Double DQN (less overestimation), Dueling head (value + advantage)
- **Selection:** checkpoint every 10k steps, scored on val; we report **best and final** weights, ≥ 3 seeds

<!--
[0:35] Adrian. The action space is small and discrete, so a Q-network fits naturally; replay lets us squeeze one year of hourly data. We tried Double DQN against Q overestimation and a Dueling head. From the start we report both the best checkpoint and the final weights, over several seeds, because one seed lies.
source: results/hypotheses.md (baseline: 300k steps, val eval every 10k steps; rules: seeds, best and final); configs/dqn_baseline.yaml
-->

---

# Baselines: the bar to clear (train / val)

Excess return vs the market (buy & hold)

| | Train | Val |
|---|---|---|
| Buy & hold | −0.0% | −0.0% |
| Always flat | **+44.0%** | **+4.3%** |
| Random (5 seeds) | −28.4 ± 15.7% | −10.2 ± 15.7% |
| MA crossover 24/168 h | +21.0% | −4.6% |
| Baseline DQN, best checkpoint | n/a | +22.3 ± 3.3% |
| Baseline DQN, final weights | n/a | +5.4 ± 7.9% |

<!--
[0:40] Ryan. The honest bar is not zero: in a falling market, doing nothing beats buy & hold by 4.3%. The MA crossover earns +21.0% excess on train but −4.6% on val, so even a classic rule doesn't transfer. The baseline DQN's final weights are +5.4%, barely above flat. 
source: results/baselines_trainval.md (always flat +4.3%, MA crossover +21.0% train / −4.6% val, random −10.2%); results/hypotheses.md "Algorithm" table (dqn_baseline final +5.4 ± 7.9%); reports/figures/03_final_summary.png
-->

---

# W1 / W4: the best checkpoint flatters

<img src="/figures/02_best_vs_final.png" class="h-95 mx-auto" />

<!--
[0:35] Adrian. The best checkpoint gets +22.3% val excess, but it is the maximum of 30 noisy evals on the same window used to pick it. The final weights keep only +5.4%. That is W1, noisy selection, and W4, drift between best and final. From here on we judge configs on final weights.
source: results/hypotheses.md "Algorithm" table (best +22.3 ± 3.3%, final +5.4 ± 7.9%); W1, W4; reports/figures/02_best_vs_final.png
-->

---

# Baseline weaknesses W1-W5

| | Weakness | Evidence (val) |
|---|---|---|
| W1 | Noisy best-of-30 selection | best +23.0% vs final +4.5% |
| W2 | Short bias from a −44% train market | short on 66-89% of val steps |
| W3 | Overtrading | 278-879 trades in 1,464 h |
| W4 | Best → final drift | Sharpe 2.64 → 0.03 |
| W5 | Memorises the train path | train Sharpe 7-12 vs val ≈ 0-2.9 |

<!--
[0:40] Ryan. Five weaknesses from the baseline analysis. The agent is mostly short because train fell; it trades hundreds of times; and it reaches train Sharpe 7 to 12 by memorising one 7,296-hour path, about 41 times over. Each weakness became one hypothesis with one change.
source: results/hypotheses.md W1-W5 and the 3-seed table at the top (+23.0% / +4.5%, Sharpe 2.64 / 0.03)
-->

---

# One change at a time: mostly no

<img src="/figures/03_group_hparam.png" class="h-90 mx-auto" />

- Double DQN: worse on every seed (−2.7%) · Dueling: +12.1% on one window
- 13 one-change experiments vs Dueling: **none beats it**; differences sit inside seed noise

<!--
[0:35] Adrian. Double DQN was worse on final weights for every seed. Dueling looked best on the single window at +12.1%. Then 13 one-change experiments: longer history, sub-episodes, fewer steps, gammas, learning rates. None beat Dueling, and most gaps were within the ±10 points of seed noise.
source: results/hypotheses.md "Algorithm" and "W5 and hyperparameters" tables; reports/figures/03_group_hparam.png
-->

---

# W6: one val window is too noisy → walk-forward (wf3)

<img src="/figures/03_walkforward.png" class="h-80 mx-auto" />

- Same val window, 2 more months of training: Dueling **+12.1% → −14.8%**
- 3 folds × 5 seeds: no config's final weights reliably beat always flat (+2.5% fold mean)

<!--
[0:45] Adrian. We moved to three walk-forward folds with markets of +9.1%, −12.4% and −4.3%. The single-window winner collapsed: Dueling went from +12.1% to −14.8% on the same window with just two more months of training. Rankings from one window are not reliable, so every later result is on wf3.
source: results/hypotheses.md W6; results/walkforward_wf3.md; reports/figures/03_walkforward.png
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

# W8-W11: inputs, capacity, features, rewards

| | Change | Verdict |
|---|---|---|
| W8 | Last 24 / 72 h as input | **Rejected:** 0/4 vote sets better, more trades, more memorisation |
| W9 | Smaller net / dropout / fewer steps | **Not supported:** less memorisation, no val gain (dropout: 74 trades vs 603) |
| W10 | Compact features + clip ±5 | **Supported via `time` only;** no candidate. Dropout + `technical` best on wf3 |
| W11 | Excess / trade-penalty / drawdown rewards | **Not supported:** all 3 inconclusive |

Note: `feature_close` and `feature_open` have ρ = −1 → the agent sees 4 inputs, not 5.

<!--
[0:40] Ryan. Raw history windows made the agent memorise more and trade more. Regularisation cut the train-val gap from 6.7 to as low as 1.1 but did not improve val; dropout's lower turnover is the useful by-product. W10: compact feature sets passed the rule only through the time features, and no config cleared the candidacy bar; dropout plus technical features had the best wf3 results, so it was declared as an extra candidate. W11: none of the three alternative rewards beat the plain log return. Also, two of the five default features carry the same information.
source: results/hypotheses.md W8-W11; results/w10_features.md; results/w11_rewards.md; results/w8_common_span.md; results/w9_regularisation.md; issue #2 comment 2026-12-02 (ρ = −1.0000)
-->

---

# Confirmation on cf3: both candidates fail

Three untouched val windows (2025-08 → 2026-02), 10-seed vote ensembles, rule fixed in advance

| | c1 | c2 | c3 | Mean | Pass? |
|---|---|---|---|---|---|
| Always flat | +7.7% | +19.2% | +21.3% | **+16.1%** | |
| **A:** Dueling + γ 0.999 | −38.4% | +41.5% | −10.7% | −2.5% | **fail** (1/3 positive) |
| **B:** + dropout + `technical` | −24.1% | −14.6% | −20.4% | −19.7% | **fail** (0/3) |

Final agent = **A, unconfirmed** (the pre-declared fallback). Nothing re-tuned after cf3.

<!--
[0:40] Adrian. On wf3 our candidate's vote ensembles averaged +7.8% against +2.5% for always flat, but it was selected on those folds. So we fixed a pass rule, then ran it once on three windows never used for selection. Both candidates failed: the market fell 16% on average there, so always flat was a very high bar, and A was positive in only one fold. By the protocol, A became the final agent, flagged as unconfirmed.
source: results/cf3_confirmation.md; results/hypotheses.md "Final result" and protocol; reports/figures/03_final_summary.png (wf3 +7.8%)
-->

---

# Eval: 2026-08-17 → 2026-09-17 (run once)

<img src="/figures/03_final_summary.png" class="h-52 mx-auto" />

| | Portfolio | Excess vs buy & hold |
|---|---|---|
| **Final agent** (A, 10-seed vote) | **+8.1%** | **−13.0%** |
| Buy & hold | +21.1% | 0.0% |
| Always flat | 0.0% | −21.1% |

<!--
[0:40] Adrian. BTC rose 21% in the eval month. The agent made 8.1% and beat staying flat by 8 points, but it lagged buy & hold by 13. It was short 56% of the time and 2x long 40%, about 313 trades: a policy learned in a falling year gave up most of a rising month. The right-hand panel is the eval; the other two are val.
source: results/hypotheses.md "Final result"; eval/eval_log.json (status complete); eval/evaluation_results.csv; reports/figures/03_final_summary.png
-->

---

# Conclusions and limitations

- **No robust edge.** Final agent failed cf3, and on eval made +8.1% but lagged buy & hold by 13 pts.
- **The bar depends on the regime:** always flat in falling markets, buy & hold in rising ones; the best checkpoint overstates skill.
- **Seed variance dominates:** ±14-19 pp between seeds; ensembles help only when seeds are near zero.
- **Less memorisation ≠ more signal** with these features.
- **Limitations:** cf3 is held out from selection, not unseen; many comparisons on wf3; one asset; a one-month eval.

<!--
[0:40] Ryan. Bottom line: we did not find a robust edge. The agent failed its confirmation and, in a rising eval month, it made money but trailed buy & hold. Lessons: compare against doing nothing and against holding, never trust one window or one seed, and regularising alone doesn't create an edge. Limits: cf3 months were in earlier training data, we compared many configs on wf3, it's one asset and the eval is one month. Thank you.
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

# B2. Feature sets and clip

<img src="/figures/01_feature_drift.png" class="h-75 mx-auto" />

- `default` (5) + `returns_vol` (10) / `technical` (9) / `time` (9)
- Max |z|: 13.9 on val, 26.8 on train · beyond ±5: 240 values train vs 22 val

<!-- source: results/hypotheses.md W10 (feature counts); issue #2 comment 2026-12-02 17:06 (13.9, 26.8, 240 vs 22) -->

---

# B3. Feature correlations

<img src="/figures/01_feature_correlations.png" class="h-95 mx-auto" />

<!-- source: reports/figures/01_feature_correlations.png; feature_close vs feature_open ρ = −1.0000 (issue #2 comment) -->

---

# B4. Rewards

| Reward | Idea | Status |
|---|---|---|
| `log_return` | env default | used everywhere |
| `excess_log_return` | return vs market (W2) | W11: inconclusive |
| `log_return_trade_penalty` | penalty per position change (W3) | W11: inconclusive |
| `log_return_drawdown_penalty` | drawdown penalty | W11: inconclusive |

<!-- source: results/w11_rewards.md -->

---

# B5. Metrics definitions

- **Excess return** = portfolio return − market (buy & hold) return
- **Always-flat excess** = −market return
- **Sharpe** = hourly returns, annualised with √8760
- **Max drawdown**, **n_trades**, **time in market**, **action distribution**

<!-- source: issue #2 interface contract (compute_metrics); results/ensembles_wf3.md header -->

---

# B6. Per-fold results (wf3, final weights)

| Config | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|
| market | +9.1% | −12.4% | −4.3% |
| dqn_baseline | +2.2 ± 27.6% | +5.3 ± 18.1% | −4.9 ± 9.5% |
| dqn_dueling | −14.9 ± 16.4% | +0.8 ± 14.8% | −14.8 ± 2.8% |
| Dueling + γ 0.999 | −4.1 ± 13.7% | +7.2 ± 14.6% | +3.0 ± 14.0% |

<!-- source: results/walkforward_wf3.md (per-fold table, seeds 0-4) -->

---

# B7. Seed variance

- Baseline, 15 seeds: **−6.2 ± 10.1%** fold-mean excess; s0-4 +0.8%, s5-9 −11.8%, s10-14 −7.6%
- Disjoint 5-seed ensembles of the baseline differ by 23-32 pp per fold (mean-Q)
- Dueling + γ 0.999 single seeds: −1.9 ± 8.9%

<!-- source: results/ensembles_wf3.md; results/hypotheses.md W7 -->

---

# B8. Full hypothesis list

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

# B9. Confirmation protocol (cf3)

| Fold | Train | Val |
|---|---|---|
| c1 | 2024-08-17 → 2025-08-17 | 2025-08-17 → 2025-10-17 |
| c2 | 2024-10-17 → 2025-10-17 | 2025-10-17 → 2025-12-17 |
| c3 | 2024-12-17 → 2025-12-17 | 2025-12-17 → 2026-02-17 |

Pass = mean excess > always flat **and** excess > 0 in ≥ 2/3 folds. ≤ 3 candidates, fixed before the run.

<!-- source: results/hypotheses.md "Final-confirmation protocol" -->
