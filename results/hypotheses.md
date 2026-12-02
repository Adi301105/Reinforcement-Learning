# Baseline weaknesses and planned experiments

Baseline: vanilla DQN, `configs/dqn_baseline.yaml` (notebook features, `log_return` reward, positions `[-1, 0, 0.5, 1, 2]`, 300k steps, val eval every 10k steps), seeds 0–2. The run outputs are in `runs/dqn_baseline/` (commit a78eada). All numbers below are on **val** (2026-06-17 → 2026-08-16) unless marked train. The eval period is not used.

| | Best checkpoint (picked on val) | Final weights | Buy & hold | Always flat |
|---|---|---|---|---|
| Val excess return vs market | +23.0 ± 2.3% | +4.5 ± 6.0% | 0.0% | +4.3% |
| Val Sharpe | 2.64 ± 0.31 | 0.03 ± 0.84 | −0.73 | 0 |
| Val trades (1,464 h) | 362 ± 119 | 643 ± 231 | 1 | 0 |
| Share of steps short (−1) | 66–89% | 18–76% | 0% | 0% |

Market context: BTC fell **−44.0%** over the train period (2025-08-17 → 2026-06-16; 7 of 11 months down; peak-to-trough −52.9%) and **−4.3%** over val.

## Final result (eval period 2026-08-17 → 2026-09-17, run once)
- **Final agent:** candidate A, Dueling + γ 0.999 (`configs/dqn_dueling_gamma0999.yaml`), 10-seed **vote** ensemble of final weights (seeds 0–9, 300k steps).
  - Retrained with `src/final.py` on 2025-08-17 → 2026-08-17 (`runs/final/dqn_dueling_gamma0999/`, commit 1327f21).
  - Evaluated **once** with `src/run_eval.py` and the notebook's unmodified `evaluate_agent` (10 episodes). Outputs: `eval/evaluation_results.csv`, `eval/eval_log.json` (status complete, clean tree at 1327f21).
- **The agent is UNCONFIRMED.**
  - Both pre-declared candidates failed the final confirmation on cf3 (see the protocol below): A had a mean excess of −2.5% against always-flat's +16.1%, positive in 1 of 3 folds; B had −19.7%, positive in 0 of 3.
  - A is submitted only because the protocol fixed it in advance as the fallback (case 4).
  - Nothing was tuned or re-selected after cf3 or after the eval run.
- **Eval result:**

  | | Portfolio return | Excess vs buy & hold (mean of 10 episodes) |
  |---|---|---|
  | **Final agent (A, vote)** | **+8.1%** (+7.3 to +9.0%) | **−13.0%** (−13.8 to −12.2%) |
  | Buy & hold | +21.1% | −0.01% (entry fee) |
  | Always flat | −0.01% | −21.1% |

  - **Market:** BTC rose **+21.1%** over the eval month. The agent made money but lagged buy & hold by 13 points, and beat always-flat by 8 points.
  - **Behaviour:**
    - The agent was short (−1) 56% of the time and 2× long 40% of the time, and made about 313 trades per episode (743 steps), with a 20.3% max drawdown.
    - Episodes differ only in the library's random initial position, so the 10 results are nearly identical.
  - **Consistent with everything above:** a policy that swings between full short and 2× long, learned on a falling year (W2, W5), gives up most of a rising month's gain.
- **Settings:** the env used the notebook's settings: positions [−1, 0, 0.5, 1, 2], trading fees 0.01% and borrow rate 0.0003% per hour. It was normalised with the final training `normalizer.json`.

## Weaknesses

### W1. Noisy best-of-30 selection
- **Evidence:**
  - The val excess return swings by up to about 0.3 between consecutive evals (seed 1: −0.42 to +0.24).
  - The best checkpoint is the maximum of 30 noisy draws, and it is reported on the same val data used to pick it, so +23% is optimistic.
  - The final weights only match always-flat (+4.5% vs +4.3%).
- **Hypothesis:** a risk-adjusted selection metric is less sensitive to a few lucky trades than raw excess return, so it picks checkpoints that generalise better.
- **Planned experiment (one change):** `train.select_metric: sharpe` (parent `dqn_baseline`).
- **How it's judged:** the gap between best and final val metrics, and the spread across seeds of the best checkpoint's val excess return and Sharpe.
- **Reporting rule from now on:** always report best *and* final weights, mean ± std over ≥ 3 seeds.

### W2. Short bias learned from a falling training market
- **Evidence:**
  - The best checkpoints are short (−1) on 66–89% of val steps.
  - On train they are short on 60–86% of steps, while the market fell 44%.
  - The val "edge" is largely a short position in a market that fell 4.3%, which may not be skill.
- **Update with 5 seeds (nuance):** the short bias is real but not universal. The baseline's best checkpoints are short on 84% / 89% / 66% / **11%** / **33%** of val steps (seeds 0–4; mean 0.57 ± 0.34), and their share of short steps on *train* is almost identical (77% / 86% / 60% / 12% / 31%).
  - A longer training history moves the bias the way W2 predicts at 2 years, but not at 4. With a 2-year history (train market **+11%**), the final weights are short on only 4–26% of val steps (mean 0.12). With a 4-year history (train market **+174%**) they are short again on 17–85% (mean 0.60).
  - So the train-period drift explains part of the bias. Seed-specific policies explain the rest.
- **Hypothesis:** the `log_return` reward pays for following the train-period drift. Rewarding the return *relative to the market* removes that incentive and forces the agent to time the market.
- **Planned experiment (one change):** `env.reward: excess_log_return`, the excess log return vs. the market, from Ryan's `REWARDS` (#2).
- **How it's judged:**
  - the val action distribution, measured as the share of short steps;
  - val excess return and Sharpe;
  - the behaviour against always-short and buy & hold.

### W3. Overtrading
- **Evidence:**
  - The agent makes 278–879 trades over 1,464 val hours, and most evals make 300–1,100.
  - On train it makes 1,634–4,621 trades over 7,296 h.
  - Fees are 0.01% per trade, and the hour-to-hour switching looks like noise-following.
- **Hypothesis:** with the plain log-return reward, switching costs almost nothing in the reward. An explicit penalty per position change gives smoother, cheaper policies.
- **Planned experiment (one change):** `env.reward: log_return_trade_penalty`, the log return minus a penalty per position change, from Ryan's `REWARDS` (#2).
- **How it's judged:** val trades and time in market, net val excess return and Sharpe.

### W4. Drift between best and final weights (instability and overfitting)
- **Evidence:**
  - **Best vs final on val:** best checkpoints come at 200k–290k steps, but the final weights lose most of it (excess +23% → +4.5%, Sharpe 2.64 → 0.03).
  - **Train vs val (memorisation):** the same weights reach train Sharpe 7–12, with train portfolio returns of +1,400% to +32,800%, against a val Sharpe of about 0–2.9.
  - **CartPole shows the same instability:** the final weights collapsed after reaching 500.
- **Hypothesis:** Q-value overestimation in vanilla DQN makes learning unstable.
- **Planned experiment (one change):** `agent.double: true`, Double DQN (next task in #1).
- **How it's judged:**
  - best vs final val excess return and Sharpe;
  - how smooth the val curve is in `train_log.csv`, measured as the std of val excess over the last 10 evals;
  - the mean Q value.
- **Follow-ups (Must-have, one change each):** a Dueling head, and the small γ / lr sweep.
- **Not addressed here:** the train/val gap (memorisation) is also a target for the feature-set experiments in #2.

### W5. Overfitting / memorisation of the train path
- **Evidence:**
  - **Train vs val:** greedy runs of the baseline's checkpoints on the train period reach a train Sharpe of 7–12, with train portfolio returns of +1,400% to +32,800% and 1,634–4,621 trades over 7,296 h. On val, the same weights have a Sharpe of about 0–2.9 (best checkpoints 2.3–2.9, final weights −0.5 to 1.0).
  - **Different markets:** the train market fell **−44.0%** (7 of 11 months down), while val fell only −4.3%.
  - **Conclusion:** the agent learns the specific path of one falling year (one 7,296-step episode, repeated about 41 times over 300k steps). It does not learn a rule that transfers.
- **Hypothesis:** more varied training data, less capacity or regularisation, and less training on the same path shrink the gap between train and val Sharpe and improve val.
- **Planned experiments (each changes one thing vs `dqn_baseline`):**
  1. **Longer training history** (Must-have): e.g. `data.train_start` 2 years earlier, so training covers rising as well as falling markets.
  2. **Random sub-episodes:** `env.max_episode_duration` (e.g. 720 h = 30 days), so episodes start at random points instead of replaying the same full path.
  3. **Smaller network / dropout / weight decay:** e.g. `hidden: [64, 64]`. Dropout and weight decay need small agent options first.
  4. **Fewer `total_steps`:** e.g. 100k instead of 300k, so the agent goes through the train path fewer times.
  5. **Positions `[0, 1]`:** long or flat only. This removes the short side and leverage the agent can overfit with, and it also tests whether W2's short bias is needed for any val edge.
- **How it's judged:**
  - the gap between train and val Sharpe, for both the best and final weights (`train.py` logs both);
  - val excess return and Sharpe;
  - the spread across seeds.

### W6. A single val window is too noisy for model selection
- **Evidence:**
  - **The val window is short and one-sided.** All selection so far uses one 2-month window (2026-06-17 → 2026-08-17, 1,464 h, market −4.3%).
  - **Seed-to-seed spread is as large as the effects.** The parent `dqn_dueling` alone has a final val excess of +12.1 ± 6.3% across seeds. Of the 13 one-change experiments, none beat it, and most differences (−4 to −13 points, paired std 7–24) sit inside that noise.
  - **The single window is selection, not test.** The best checkpoint is the luckiest of 30 evals on the same window (W1), and a regime-specific policy such as "mostly short" can look good on one falling window by chance (W2).
- **Hypothesis:** averaging over several val windows with different market regimes gives a less noisy and less regime-specific estimate, so real differences between configs show up and lucky ones don't.
- **Planned change (methodology, before more experiments):** **walk-forward validation** with 3 folds.
  - Each fold trains on the 1 year before its val window and validates on 2 months: 2026-02-17 → 04-17, 2026-04-17 → 06-17 and 2026-06-17 → 08-17. Nothing on or after 2026-08-17 is used.
  - Configs are compared on final weights over 3 folds × 5 seeds, plus the number of (fold, seed) pairs that beat the parent.
  - A 5-seed ensemble (mean Q-values of the final weights) is added as an evaluation-only variant.
- **Caveat:** the folds share training data (fold 1's val months are inside fold 3's training year), so they are not independent samples.
- **Result (wf3, run at 2db79aa; full report in `results/walkforward_wf3.md`):** W6 is confirmed, strongly. Val market return per fold: +9.1% / −12.4% / −4.3%. Always-flat therefore has an excess of −9.1 / +12.4 / +4.3%, mean **+2.5%**.
  - **The single-window ranking does not survive.** On the *same* val window (fold 3 = 2026-06-17 → 08-17), but training from 2025-06-17 instead of 2025-08-17 (2 more months of data), `dqn_dueling`'s final val excess goes from +12.1 ± 6.3% (5/5 seeds positive) to **−14.8 ± 2.8% (5/5 seeds negative)**. The baseline goes from +5.4% to −4.9%. Earlier conclusions drawn from the single window ("Dueling is the best config") are not reliable.
  - **Final weights, mean ± std over 3 folds × 5 seeds:**

    | Config | Excess | Pairs beating `dqn_baseline` | Pairs beating always-flat |
    |---|---|---|---|
    | dqn_baseline | +0.8 ± 18.9% | — | 8/15 |
    | dqn_dueling | −9.6 ± 14.2% | 3/15 | 2/15 |
    | Dueling + γ 0.999 | +2.0 ± 13.9% | 9/15 | 7/15 |
    | Dueling + lr 1e-3 (about 63 trades) | −0.9 ± 13.3% | 7/15 | 5/15 |
    | Dueling + positions [0, 1] | −0.3 ± 7.5% | 7/15 | 3/15 |
    | Dueling + 100k steps | −7.7 ± 9.4% | 6/15 | 2/15 |
    | Dueling + 2-year history (600k steps) | −3.8 ± 14.8% | 6/15 | 3/15 |

    - `select_metric: sharpe` leaves the final weights identical to `dqn_dueling`, as it should; its best checkpoint differs only in fold 2.
    - **No single config's final weights reliably beat always-flat or buy & hold.** The pair counts sit near chance.
  - **Best checkpoints average +12% to +36% excess.** These are selected on the same val windows, so they are optimistic (W1).
  - **The seed ensemble (mean Q of the 5 final weights) is the most promising signal.** *(Superseded by W7: this did not replicate with seeds 5–14; see W7.)* The `dqn_baseline` ensemble gets **+17.2 / +26.1 / +7.7%** excess (Sharpe 2.38 / 1.91 / 0.32), so it beats always-flat and buy & hold in **all 3 folds**. Its individual seeds average +0.8%. No other config's ensemble is positive in all folds; `dqn_dueling`'s is +39.1 / +1.2 / −18.5%.
  - **Caveat:** this is only 3 folds. It should be confirmed, for example with more folds or more seeds per ensemble, before it is relied on.

### W7. Seed ensembling reduces policy variance
- **Evidence (wf3, W6):**
  - **Single seeds are extremely noisy.** One config's final weights spread by ±14–19 points of val excess return across seeds, and seeds of the same config often take opposite positions for weeks.
  - **One ensemble looked very good.** The 5-seed mean-Q ensemble of `dqn_baseline` was the only variant positive in all 3 folds (+17.2 / +26.1 / +7.7% excess), while its individual seeds averaged +0.8%.
  - **But it is one config, 5 seeds and 3 folds.** It could be luck: a different set of 5 seeds might give a very different ensemble.
- **Hypothesis:** averaging the members' Q-values (or votes) cancels seed-specific noise. If so:
  1. an ensemble does at least as well as the mean of its members;
  2. two *disjoint* 5-seed ensembles of the same config agree with each other far more than two single seeds do;
  3. a 10-seed ensemble varies less than a 5-seed one.
  
  If instead the earlier result was luck, the two disjoint 5-seed ensembles disagree by about as much as single seeds do.
- **Planned experiment (wf3 folds only; no new folds or data):**
  - **Configs and seeds:** `dqn_baseline` and Dueling + γ 0.999, the best single-seed config under wf3, each trained with new seeds 5–14.
  - **Compared on final weights, per fold and mean over folds:**
    - single seeds 0–14: mean ± std;
    - 5-seed ensembles of seeds 0–4 and seeds 5–9 (disjoint);
    - a 10-seed ensemble of seeds 5–14;
    - each ensemble as **mean-Q** and as **majority vote** (ties broken by mean Q).
  - **How it's judged** (fixed before the seeds 5–14 results exist), per mode and per fold plus the fold mean:
    1. **Ensemble gain:** ensemble excess minus the mean of its own members. Supported if it is > 0 in most (fold, ensemble) cells.
    2. **Disjoint 5-seed agreement:** the mean of the three disjoint 5-seed gaps |s0-4 − s5-9|, |s0-4 − s10-14| and |s5-9 − s10-14| is compared with the mean absolute pairwise difference between single seeds. Supported if it is clearly smaller, e.g. under half.
    3. **10 seeds vs 5:** |s5-14 − s0-4|, which shares no seeds, is compared with the mean disjoint 5-vs-5 gap from (2). Supported if it is smaller in most folds.
    4. **Mode:** mean-Q vs vote on fold-mean excess and on the number of positive folds.
- **Result (wf3, seeds 5–14 trained at e42b3e7; full tables in `results/ensembles_wf3.md`).**
  - **W7 is not supported for `dqn_baseline`. W6's +17% baseline ensemble was a lucky draw.**
    - The two disjoint 5-seed ensembles get **−11.4%** (s5-9) and **−14.9%** (s10-14) fold-mean excess, against +17.0% for s0-4. The 10-seed ensemble (s5-14) gets **−20.0%**.
    - The single seeds were lucky as well: seeds 0–4 average +0.8%, seeds 5–9 −11.8%, seeds 10–14 −7.6%. Over all 15 seeds: −6.2 ± 10.1%.
    - **Criterion 1 (ensemble gain):** positive in 6/12 cells (mean-Q) and 2/12 (vote). Fails.
    - **Criterion 2 (disjoint agreement):** the disjoint 5-seed gaps are 23–32 pp per fold (mean-Q), *larger* than the single-seed pairwise differences of 11–26 pp. Fails.
    - **Criterion 3 (10 vs 5 seeds):** the 10-seed ensemble is closer than a typical 5-vs-5 gap in 0/3 folds for both modes. Fails.
  - **W7 is partly supported for Dueling + γ 0.999.**
    - **Criterion 1:** ensemble gain is positive in 7/12 cells (mean-Q) and **9/12** (vote). Fold-mean excess is +1.7 / +10.9 / −0.7 / +0.2% for s0-4 / s5-9 / s10-14 / s5-14 with mean-Q, and **+5.0 / +11.1 / +9.2 / +6.0%** with vote. Its single seeds average −1.9 ± 8.9%.
    - **Criterion 2:** the disjoint 5-seed gaps (mean of the 3) are 8–17 pp per fold with mean-Q and 7–26 pp with vote, against single-seed pairwise differences of 15–26 pp. They are smaller in most folds but not under half. On the fold mean they are 7.7 pp (mean-Q) and **4.1 pp (vote)** against 10.4 pp, so vote passes "under half" there.
    - **Criterion 3:** |s5-14 − s0-4| is below the mean disjoint gap in 2/3 folds (mean-Q) and 1/3 (vote). Mixed.
    - **Decision-rule check (wf3, not the confirmation):** these variants are positive in ≥ 2/3 folds and above always-flat (+2.5%) on the fold mean: s0-4 vote, s5-9 mean-Q, s5-9 vote, s10-14 vote and s5-14 vote. The 10-seed mean-Q (+0.2%) fails.
  - **Mode (criterion 4):** no universal winner. For `dqn_baseline`, mean-Q beats vote in every seed set. For γ 0.999, vote is at least as good as mean-Q in 4/4 seed sets (fold mean).
  - **Conclusion:**
    - Seed variance is so large that 5 seeds are not enough to rank configs or ensembles; even 5-seed *ensembles* of the same config disagree by 20–30 pp.
    - Ensembling helps a config whose single seeds are near zero (γ 0.999, especially with vote). It does not rescue the baseline.
    - Until the features and rewards change the picture, Dueling + γ 0.999 with a vote ensemble is the most consistent variant on wf3. It is still only modestly above always-flat (+5 to +11% vs +2.5% fold mean), with fold 3 often negative.

### W8. A one-candle observation carries too little information
- **Evidence:**
  - **What the agent sees:** one hour. The observation is that hour's 5 normalised notebook features (the 1-hour return, open/high/low relative to close, and volume relative to its 7-day max) plus the 2 position features.
  - **What it cannot see:** any trend, momentum or volatility regime longer than one hour.
  - **What it does instead:** it switches position hundreds of times per val window (500–900 trades in about 1,450 h) and its policies flip with the seed (W6, W7). That fits reacting to hourly noise.
- **Hypothesis:** giving the agent the last *N* hours of the same features lets it condition on short-term trend and volatility. That should improve final-weight val excess and lower turnover. The effect should grow from 24 h (1 day) to 72 h (3 days).
- **Planned experiment (wf3 folds; seeds 0–14):**
  - **Parent and children:** parent is Dueling + γ 0.999 (`dqn_dueling_gamma0999`). Children change only `env.windows`: **24** and **72**. The env stacks the last *N* observations, and the agent flattens them, e.g. 24 × 7 = 168 inputs. The network otherwise stays the same.
  - **Report:** the same format as W7, i.e. single seeds, 5-seed ensembles (s0-4, s5-9, s10-14) and the 10-seed ensemble (s5-14). W8 uses **vote** ensembles, the leading mode for the parent in W7.
  - **Caveat:** with `windows` = N, the env starts its episodes at hour N − 1 of the split. Val is therefore scored on 1,441 h (N = 24) or 1,393 h (N = 72) instead of 1,464 h, and market and always-flat references are computed on the same shortened span.
- **Measurement amendment** (decided before any W8 results, after measuring the spans):
  - **The shortened span matters.** Val is scored on 1,393 / 1,441 / 1,441 h for windows 24 and 1,345 / 1,393 / 1,393 h for windows 72 (folds 1 / 2 / 3; fold 1's val window is only 1,416 h). That moves the market return per fold:
    - parent: +9.1 / −12.4 / −4.3%;
    - win24: +11.3 / −14.8 / −2.5%;
    - win72: +12.2 / −11.0 / −1.0%.
    
    Shifts of 2–3 points are the size of the effects being judged.
  - **Primary comparison:** therefore made on a **common span**. For each child (24 or 72), the parent's val histories (single seeds and ensembles) are cut to start at the child's first scored hour, and all metrics, including the market and always-flat references, are recomputed on that same span.
  - **Secondary:** the uncut numbers are reported alongside.
- **How it's judged** (fixed before the results), against the parent on the same folds and seeds, on the common span:
  1. **Single seeds:** final val excess beats the parent in most of the 45 (fold, seed) pairs, and the mean over folds × seeds is higher.
  2. **Vote ensembles:** the fold-mean excess of s0-4, s5-9, s10-14 and s5-14 is higher than the parent's same ensembles in at least 3 of 4.
  3. **Turnover:** mean final val n_trades is lower than the parent's.
  4. **Dose response:** 72 h ≥ 24 h on criteria 1–2.
- **Result (wf3, seeds 0–14, run at 623dcdf; `results/w8_common_span.md`, `results/ensembles_wf3_w8.md`): W8 is rejected.** On the common span vs the parent Dueling + γ 0.999:

  | Criterion | win24 | win72 |
  |---|---|---|
  | 1. Single seeds beat parent | **15/45** pairs; mean final excess −12.4 ± 21.1% vs −1.6 ± 19.3% | **16/45**; −12.4 ± 17.6% vs −3.7 ± 18.0% |
  | 2. Vote ensembles higher (fold mean) | **0/4** (−21.0 / −17.8 / −23.7 / −14.7% vs +1.1 / +9.0 / +10.7 / +5.7%) | **0/4** (−13.1 / −14.8 / −22.7 / −17.3% vs −3.4 / +6.8 / +10.3 / +5.6%) |
  | 3. Turnover lower | no: 948 vs 591 trades | no: 904 vs 574 trades |

  - **Criterion 4 (dose response):** 72 h beats 24 h in 20/45 single-seed pairs and 3/4 vote sets, so 72 h is slightly less bad. Both are far worse than no window.
  - **Uncut numbers (secondary)** give the same verdicts.
  - **Interpretation: more inputs mean more memorisation, not more signal.** Final train Sharpe rises from 5.98 (parent) to 10.12 (win24) and 9.83 (win72), and the train − val Sharpe gap nearly doubles (6.7 → 12.4 / 11.8). The same 300k steps over the same one-year path, with 168 or 504 inputs instead of 7, let the network fit the train path more closely (cf. W5). The extra history makes the agent trade *more*, not less.
  - **Not tested here:** windows combined with regularisation, a smaller network or more varied data. Raw stacked windows of the notebook features do not help.

### W9. Regularisation reduces memorisation and improves val
- **Evidence:**
  - **W5:** the train − val Sharpe gap is large (9.6 for `dqn_dueling` on the single window). Changes that shrank it (fewer steps, more history, lr 1e-3) did not improve val, but none of them restricted the *network* itself.
  - **W8:** more inputs (168 or 504 instead of 7) raised final train Sharpe from 6.0 to about 10, nearly doubled the gap (6.7 → 12.4 / 11.8) and made val clearly worse. So capacity relative to the data is a lever on val, at least in the harmful direction.
- **Hypothesis:** restricting the Q-network (fewer parameters, weight decay or dropout) or training it less reduces memorisation of the one-year train path *and* improves final-weight val excess.
- **Planned experiment (wf3 folds; seeds 0–14; agent-side only, the env, data and features are unchanged):**
  - **Parent:** Dueling + γ 0.999 (`dqn_dueling_gamma0999`; hidden [128, 128], Adam, 300k steps).
  - **Children, one change each:**

    | Config | Change |
    |---|---|
    | `dqn_dueling_gamma0999_hid32x32` | `agent.hidden` [32, 32] |
    | `dqn_dueling_gamma0999_hid64` | `agent.hidden` [64] (one hidden layer) |
    | `dqn_dueling_gamma0999_wd1e-4` | `agent.weight_decay` 1e-4 (AdamW instead of Adam) |
    | `dqn_dueling_gamma0999_drop02` | `agent.dropout` 0.2 in the Q-network |
    | `dqn_dueling_gamma0999_steps150k` | `train.total_steps` 150k (from 300k) |

  - **Implementation notes, fixed before the runs:**
    - **Dropout:** applied after every hidden ReLU of the trunk. It is active only when the online network computes Q(s, a) inside the loss. The target network, and every action choice (exploration's greedy step, the val/train evaluation episodes, `choose_action_eval`, Double DQN's argmax), use the network in eval mode, i.e. without dropout.
    - **Weight decay:** decoupled (AdamW), on all parameters of the online network. Default `weight_decay` 0 keeps plain Adam.
    - **Defaults are bit-identical:** with `dropout` 0 and `weight_decay` 0, no dropout layer is created and the optimiser stays `torch.optim.Adam`. This is checked by retraining an existing wf3 run and comparing its weights and metrics exactly.
    - **Known before running: the weight-decay child is close to a null control.** AdamW shrinks each weight by lr × wd = 1e-8 per gradient step. Over about 74k gradient steps that is about 0.07% in total, before gradients. A clear effect from this child would be surprising. A stronger value would be a separate, later change.
    - **150k steps:** ε still decays over the first 50k steps, and checkpoints are still every 10k steps. Training covers about 20 passes of the train path instead of 41.
  - **Report:** the W7/W8 format. Single seeds (45 (fold, seed) pairs), **vote** ensembles s0-4, s5-9, s10-14 and s5-14 (mean-Q as secondary), the train − val Sharpe gap, final train Sharpe and trades. All configs score the same val span (no windows), so no span correction is needed.
- **How it's judged** (fixed before the results), for each child against the parent on the same folds and seeds, final weights, val:
  1. **Memorisation:** the mean final train − val Sharpe gap over the 45 pairs is lower than the parent's.
  2. **Single seeds:** final val excess beats the parent in at least 23 of the 45 pairs, and the mean over folds × seeds is higher.
  3. **Vote ensembles:** the fold-mean excess is higher than the parent's same ensemble in at least 3 of the 4 seed sets.
  - **Verdict per child:**
    - **supported** if 1, 2 and 3 all hold;
    - **memorisation only** if 1 holds but 2 or 3 fails (the W5 pattern);
    - **rejected** otherwise.
  - **W9 overall** is supported if at least one child is supported.
  - **Multiple comparisons:** these are 5 children on a fold set already used many times, so a supported child is not confirmed by this. It can only become a confirmation candidate, written into the protocol before the cf3 run. Trades are reported but are not a criterion.
- **Result (wf3, seeds 0–14, run at ec8ebfc; `results/w9_regularisation.md`, `results/ensembles_wf3_w9.md`): W9 is not supported.** No child passes all 3 criteria. Every child that changes the network reduces memorisation, but none improves val consistently.

  | Child | 1. Gap (parent 6.69) | Final train Sharpe (parent 5.98) | 2. Pairs won; mean excess (parent −1.9 ± 18.8%) | 3. Vote s0-4 / s5-9 / s10-14 / s5-14 (parent +5.0 / +11.1 / +9.2 / +6.0%) | Trades (parent 603) | Verdict |
  |---|---|---|---|---|---|---|
  | hidden [32, 32] | 3.91 | 2.40 | 19/45; −8.6 ± 15.2% | −17.2 / +6.7 / +4.9 / +1.4% (0/4) | 675 | memorisation only |
  | hidden [64] | 1.88 | 0.33 | 19/45; −8.1 ± 15.5% | +13.3 / −0.1 / −11.9 / −12.4% (1/4) | 701 | memorisation only |
  | weight decay 1e-4 | 6.69 | 5.98 | 0/45 (all ties); −1.9 ± 18.8% | identical to the parent (0/4) | 603 | rejected (no-op, see below) |
  | dropout 0.2 | **1.10** | 1.01 | **28/45; +2.3 ± 11.2%** | +4.0 / **+17.8** / +1.3 / +4.5% (1/4) | **74** | memorisation only |
  | 150k steps | 3.02 | 2.31 | 23/45; −2.3 ± 19.1% | −23.4 / −10.4 / −4.9 / −15.8% (0/4) | 782 | memorisation only |

  - **Weight decay 1e-4 was an exact no-op.** AdamW multiplies each weight by 1 − lr × wd = 1 − 1e-8, which rounds to exactly 1.0 in float32 (the smallest lr × wd that changes a float32 weight is about 3e-8). The 45 runs are bit-identical to the parent (same weights, metrics and ensembles), so "0/45" means 45 ties, not 45 losses. Before the run it was expected to be close to a null control. A real test needs lr × wd ≳ 1e-6 (e.g. wd 1e-2 at lr 1e-4) and would be a new, separately declared change.
  - **Dropout 0.2 is the only child better than the parent on single seeds.** It wins 28/45 pairs, has a higher mean (+2.3% vs −1.9%) and less than two thirds of the parent's spread (± 11.2 vs ± 18.8). It trades 8× less (74 vs 603 trades; it holds its −1 / 2 positions for long stretches), and its mean single-seed excess per fold is −2.3 / +4.3 / +4.9% (positive in 2 of 3 folds; parent −9.2 / +6.6 / −3.2%). But its vote ensembles beat the parent's in only 1 of 4 sets, and its single-seed mean only equals always-flat (+2.5%). So it fails criterion 3 and stays "memorisation only" by the pre-declared rule.
  - **Smaller networks and fewer steps cut memorisation without helping val.** This is the same pattern as W5. hidden [64] barely fits the train path at all (train Sharpe 0.33), and 150k steps makes the ensembles clearly worse.
  - **Interpretation:** memorisation is not the only reason val is weak. Cutting the train − val gap from 6.7 to 1–4 does not by itself produce a val edge with the current 5 features. Dropout's lower turnover and lower seed spread are the most useful by-products, and are relevant to W3 (overtrading) and W7 (seed variance).
  - **Leading candidate unchanged.** Dropout 0.2 is not promoted, because it failed the pre-declared criterion 3. Whether it becomes a confirmation candidate is a separate decision, to be written into the protocol before the cf3 run.

### W10. Compact multi-horizon features give the agent usable signal
- **Evidence:**
  - **What the agent sees:** the `default` features are one hour of price action (1-hour return, open/high/low relative to close, volume relative to its 7-day max). The agent has no view of trend, momentum, volatility regime or time of day.
  - **W8:** giving it that history as raw stacked hours (168 or 504 inputs) caused memorisation, not signal.
  - **W9:** less memorisation alone did not create a val edge with these 5 features.
  - **So the open question:** do a few *summarised* longer-horizon inputs help, i.e. Ryan's compact feature sets (`src/features.py`), each `default` plus one group, 9–10 features?
  - **Outliers:** on real wf3 data some z-scored val features reach about 14 standard deviations, so the sets are tested with the ±5 clip on.
- **Hypothesis:** adding one compact group of longer-horizon features (`returns_vol`, `technical` or `time`) improves final-weight val excess over the same config without it.
- **Planned experiment (wf3 folds; seeds 0–14; final weights; val only):**
  - **Configs, one change each vs their parent:**

    | Config | Parent | Change |
    |---|---|---|
    | `dqn_dueling_gamma0999_clip5` (clip control) | `dqn_dueling_gamma0999` | `data.clip` 5 |
    | `dqn_dueling_gamma0999_clip5_rv` | `..._clip5` | `data.feature_set` returns_vol (10 features) |
    | `dqn_dueling_gamma0999_clip5_tech` | `..._clip5` | `data.feature_set` technical (9 features) |
    | `dqn_dueling_gamma0999_clip5_time` | `..._clip5` | `data.feature_set` time (9 features) |
    | `dqn_dueling_gamma0999_clip5_drop02` (dropout control) | `..._clip5` | `agent.dropout` 0.2 |
    | `dqn_dueling_gamma0999_clip5_drop02_rv` | `..._clip5_drop02` | `data.feature_set` returns_vol |
    | `dqn_dueling_gamma0999_clip5_drop02_tech` | `..._clip5_drop02` | `data.feature_set` technical |
    | `dqn_dueling_gamma0999_clip5_drop02_time` | `..._clip5_drop02` | `data.feature_set` time |

  - **Clip:** `data.clip` 5 clips every z-scored feature to [−5, 5] after normalisation, the same way in train, val and eval. Default off, so all earlier runs stay valid.
  - **Same val span:** all sets keep the same train and val rows; only `technical`'s warm-up loads 7 more days before `train_start`. So no span correction is needed.
  - **Report:** the W9 format. Single seeds (45 (fold, seed) pairs), **vote** ensembles s0-4, s5-9, s10-14 and s5-14 (mean-Q as secondary), the train − val Sharpe gap, trades, and per-fold results (single-seed mean and vote ensembles per fold), with always-flat per fold for reference.
- **How it's judged** (fixed before the results), each child against its own parent on the same folds and seeds, final weights, val:
  1. **Single seeds:** final val excess beats the parent in at least 23 of the 45 pairs, and the mean over folds × seeds is higher.
  2. **Vote ensembles:** the fold-mean excess is higher than the parent's same ensemble in at least 3 of the 4 seed sets.
  - **Verdict per comparison:** **better** if 1 and 2 both hold; **worse** if the parent satisfies 1 and 2 against the child; **inconclusive** otherwise. The train − val gap and trades are reported but are not criteria.
  - **Per feature set:** **supported** if it is *better* in at least one of its two comparisons (without dropout, vs `_clip5`; with dropout, vs `_clip5_drop02`) and *worse* in neither.
  - **W10 overall** is supported if at least one feature set is supported.
  - **Controls (not part of the W10 verdict):**
    - **Clip vs `dqn_dueling_gamma0999`:** expected to be close to neutral. If it is *worse*, the feature-set comparisons still stand (they are made against a clipped parent), but clipping is not carried forward.
    - **`_clip5_drop02` vs `_clip5`:** repeats W9's dropout comparison with the clip on.
  - **Multiple comparisons:** these are 8 comparisons on a fold set used many times. A supported feature set is not confirmed by this. To be *named* a confirmation candidate (written into the protocol before the cf3 run), its config's vote ensembles must also beat always-flat's fold mean (+2.5%) in at least 3 of the 4 seed sets.
  - **Candidacy bar, as decided after pre-registration but before the results:** read strictly. A config is named a candidate only if its feature set is supported, its *own* comparison is *better*, and its vote ensembles clear the bar.
- **Result (wf3, seeds 0–14, run at 2e04e0f; `results/w10_features.md`, `results/ensembles_wf3_w10.md`):** W10 is **supported by the pre-declared rule, via `time` only**, but **no config becomes a confirmation candidate**.

  | Child vs parent | Kind | 1. Pairs won (lost); mean excess | 2. Vote sets higher (lower) | Gap (parent) | Trades (parent) | Verdict |
  |---|---|---|---|---|---|---|
  | clip5 vs gamma0999 | control | 21/45 (24); −2.7% vs −1.9% | 2/4 (2) | 7.86 (6.69) | 709 (603) | inconclusive |
  | clip5_rv vs clip5 | returns_vol | 16/45 (29); −8.9% vs −2.7% | 0/4 (4) | 12.17 (7.86) | — | **worse** |
  | clip5_tech vs clip5 | technical | 18/45 (27); −11.8% vs −2.7% | 0/4 (4) | 12.62 (7.86) | — | **worse** |
  | clip5_time vs clip5 | time | 23/45 (22); −1.3% vs −2.7% | 1/4 (3) | 17.69 (7.86) | — | inconclusive |
  | clip5_drop02 vs clip5 | control | 27/45 (18); +0.9% vs −2.7% | 1/4 (3) | 1.56 (7.86) | 86 (709) | inconclusive |
  | clip5_drop02_rv vs clip5_drop02 | returns_vol | 23/45 (22); +2.0% vs +0.9% | 2/4 (2) | 5.81 (1.56) | 124 (86) | inconclusive |
  | clip5_drop02_tech vs clip5_drop02 | technical | **29/45 (16); +7.6% vs +0.9%** | **3/4 (1)** | 3.99 (1.56) | 103 (86) | **better** |
  | clip5_drop02_time vs clip5_drop02 | time | 23/45 (22); +2.8% vs +0.9% | 3/4 (1) | 7.22 (1.56) | 175 (86) | **better** |

  - **Per feature set:**
    - `returns_vol`: not supported (worse without dropout).
    - `technical`: **not supported**. It is *better* with dropout but *worse* without, and the rule excludes any set that is worse in either comparison.
    - `time`: **supported** (better with dropout, inconclusive without).
  - **Candidacy bar** (vote fold-mean > always-flat's +2.5% in ≥ 3 of 4 sets):
    - clip5_drop02_time: **2/4** (+2.0 / +22.6 / −4.1 / +7.9%), so not met. **No candidate.**
    - clip5_drop02_tech: **3/4** (+16.0 / +0.5 / +10.7 / +8.7%), so met, but its feature set is not supported, so by the strict rule it is not a candidate either.
  - **Without dropout, more features mean more memorisation (W8 again):** returns_vol and technical raise the train − val gap from 7.9 to 12.2 / 12.6 and lose clearly; time raises it to 17.7.
  - **With dropout, features can help:** under dropout 0.2 the gap stays at 4–7 and every feature set is at least level with its parent.
    - **clip5_drop02_tech is the strongest config in the project so far on wf3:** single-seed mean +7.6% (per fold −2.1 / +13.1 / +11.8%, above always-flat in all 3 folds: −9.1 / +12.4 / +4.3%), 103 trades, and vote ensembles at +16.0 / +0.5 / +10.7 / +8.7%.
    - It is still a result selected among 8 comparisons on a heavily reused fold set.
  - **Controls:**
    - **Clip 5 is close to neutral** (inconclusive; it clips about 0.3% of train values).
    - **Dropout under clip repeats W9:** a better single-seed mean, 8× fewer trades and a much smaller gap, but not better vote ensembles (1/4).
  - **Leading candidate unchanged** under the pre-declared rules: Dueling + γ 0.999, vote ensemble. Whether to add clip5_drop02_tech as a candidate, despite the per-set rule, is an explicit decision to record here before the cf3 run if taken.

### W11. The training reward, not the inputs, drives the short bias and overtrading
- **Evidence:**
  - **Short bias (W2):** with the plain log return the agent is paid for following the training period's drift. Wf3 policies spend about 40–57% of val hours short (parent Dueling + γ 0.999, final weights).
  - **Overtrading (W3):** the parent makes about 600 trades per 2-month val window (W9/W10 reports), and every trade costs fees.
  - **Drawdowns:** the reward ignores the risk path, so large equity swings cost nothing beyond their log return.
  - **What W9/W10 showed:** dropout cuts trading 8× and helps single seeds. So the *training signal*, not only capacity or inputs, shapes the policy.
- **Hypothesis:** a reward that removes the market drift (excess log return), charges for each position change (trade penalty), or penalises new drawdown improves final-weight val excess over the plain log return.
- **Planned experiment (wf3 folds; seeds 0–14; final weights; val only):**
  - **Parent:** Dueling + γ 0.999 (`dqn_dueling_gamma0999`, reward `log_return`). The W10 result named no candidate, so the parent is unchanged.
  - **Children, one change each (`env.reward`):**

    | Config | Reward (Ryan's `REWARDS`, `src/envs.py`) |
    |---|---|
    | `dqn_dueling_gamma0999_rexcess` | `excess_log_return`: log(pv_t / pv_t−1) − log(close_t / close_t−1) |
    | `dqn_dueling_gamma0999_rtrade` | `log_return_trade_penalty`: log return − 5e-4 per position change |
    | `dqn_dueling_gamma0999_rdd` | `log_return_drawdown_penalty`: log return − 1.0 × each increase of the drawdown |

  - **The constants are Ryan's, fixed in `src/envs.py` before these runs** (TRADE_PENALTY 5e-4, DRAWDOWN_PENALTY 1.0). They are not tuned here. Another value would be a new reward and a new, separately declared change.
  - **Metrics are unaffected by the reward:** everything is judged on portfolio-based val metrics (`src/metrics.py`), so rewards with different scales are compared fairly.
  - **Report:** the W10 format. Single seeds (45 pairs), vote ensembles s0-4 / s5-9 / s10-14 / s5-14 (mean-Q secondary), per-fold results with always-flat, the train − val Sharpe gap and trades.
    - Also reported, not criteria: the share of val hours short (W2, aimed at the excess reward), trades (W3, aimed at the trade penalty) and max drawdown (aimed at the drawdown penalty).
- **How it's judged** (fixed before the results), each child against the parent on the same folds and seeds, final weights, val:
  1. **Single seeds:** final val excess beats the parent in at least 23 of the 45 pairs, and the mean over folds × seeds is higher.
  2. **Vote ensembles:** the fold-mean excess is higher than the parent's same ensemble in at least 3 of the 4 seed sets.
  - **Verdict per child:** **better** if 1 and 2 hold; **worse** if the parent satisfies 1 and 2 against the child; **inconclusive** otherwise. Ties count for neither side.
  - **Per reward:** **supported** if *better*.
  - **W11 overall** is supported if at least one reward is supported.
  - **Candidacy bar (the same as W10, strict):** a child is named a confirmation candidate only if it is *better* and its vote ensembles beat always-flat's fold mean (+2.5%) in at least 3 of the 4 seed sets.
  - **Multiple comparisons:** 3 comparisons on a reused fold set. A candidate is still only a candidate, and is confirmed or not by the cf3 protocol.
- **Result (wf3, seeds 0–14, run at b50cedd; `results/w11_rewards.md`, `results/ensembles_wf3_w11.md`): W11 is not supported.** All three rewards are *inconclusive* against the plain log return, and none is a candidate.

  | Reward | 1. Pairs won (lost); mean excess (parent −1.9%) | 2. Vote sets higher (lower) | Vote s0-4 / s5-9 / s10-14 / s5-14 (parent +5.0 / +11.1 / +9.2 / +6.0%) | Short share (46.2%) | Trades (603) | Max DD (22.3%) | Verdict |
  |---|---|---|---|---|---|---|---|
  | excess log return | 23/45 (22); −5.6% | 0/4 (4) | −7.2 / +5.3 / −4.8 / −2.8% | 40.3% | 757 | 23.6% | inconclusive |
  | trade penalty 5e-4 | 20/45 (25); −5.3% | 2/4 (2) | +14.2 / +0.2 / −8.9 / +13.3% | 38.5% | 544 | 23.6% | inconclusive |
  | drawdown penalty 1.0 | 21/45 (24); −1.5% | 0/4 (4) | +1.2 / +2.9 / −6.6 / −0.0% | **26.2%** | 673 | **18.0%** | inconclusive |

  - **None of the rewards changes the outcome.** All three move the behaviour they aim at only a little, or in the wrong direction:
    - **Excess reward:** cuts the short share only a little (46 → 40%), *raises* trading (603 → 757), and loses all 4 vote sets.
    - **Trade penalty:** at 5 × the fee, reduces trades by only 10% (603 → 544). It is far weaker than dropout's 8× (W9/W10).
    - **Drawdown penalty:** has the clearest behavioural effect. The short share drops from 46% to 26%, max drawdown falls from 22.3% to 18.0%, and the seed spread is smaller (± 10–12 vs ± 13–23 per fold). But its excess return is not higher, and its vote ensembles lose 4/4.
  - **Train − val gap:** unchanged or slightly higher (7.1 / 7.1 / 8.2 vs 6.7). The reward does not address memorisation.
  - **Leading candidates unchanged.** The constants were Ryan's fixed values and were not tuned. A larger trade penalty would be a new, separately declared change.

## Final-confirmation protocol (fixed before looking; do not change after evaluation)
- **Purpose:** wf3 has been used for many comparisons, so it is no longer a clean estimate. The candidates selected on wf3 get **one** confirmation on windows that no model selection has used.
- **Confirmation folds (cf3):** 3 val windows of 2 months, each training on the **1 year** before its val window (calendar years, end-exclusive, UTC):

  | Fold | Train | Val |
  |---|---|---|
  | c1 | 2024-08-17 → 2025-08-17 | 2025-08-17 → 2025-10-17 |
  | c2 | 2024-10-17 → 2025-10-17 | 2025-10-17 → 2025-12-17 |
  | c3 | 2024-12-17 → 2025-12-17 | 2025-12-17 → 2026-02-17 |

  - **Status: not evaluated.** These windows are not used as **val** (for selection or evaluation) before the confirmation run.
  - **Honest caveat:** they are not unseen data.
    - The same months were in the **training** data of earlier runs: the single-window runs train on 2025-08-17 → 2026-06-17, and the wf3 folds train on the year before each wf3 window.
    - We have seen their market direction: the train period was falling, and W5's evidence quotes the −44% train-period move.
    - So cf3 is held out from *model selection*, not from the project.
- **Candidates:** to be decided before the confirmation run.
  - **Current leading candidate (recorded after W7, at 372537a; not final):** Dueling + γ 0.999 (`configs/dqn_dueling_gamma0999.yaml`), **vote ensemble of the final weights**, 300k steps, each fold training on the 1 year before its val window.
    - **Evidence on wf3:** vote ensembles get +5.0 / +11.1 / +9.2 / +6.0% fold-mean excess (s0-4 / s5-9 / s10-14 / s5-14), against always-flat +2.5%.
    - **Still open:** the number of seeds (5 or 10) and which seeds. Ryan's features and rewards may replace this candidate. W8 (observation windows) was rejected, W9 (regularisation) was not supported, W10 (feature sets) named no candidate, and W11 (rewards) was not supported, so the candidate is unchanged. The final list (≤ 3) is fixed before the confirmation run.
  - **Explicitly declared extra candidate (recorded after W10, before any W11 run; not final):** Dueling + γ 0.999 + clip 5 + dropout 0.2 + `technical` features (`configs/dqn_dueling_gamma0999_clip5_drop02_tech.yaml`), **vote ensemble of the final weights**, 300k steps, each fold training on the 1 year before its val window.
    - **Why it is declared:** it has the best single-seed and vote results on wf3 so far.
      - Single seeds: +7.6% mean final excess, above always-flat in all 3 folds (−2.1 / +13.1 / +11.8% vs −9.1 / +12.4 / +4.3%).
      - Vote ensembles: +16.0 / +0.5 / +10.7 / +8.7% (s0-4 / s5-9 / s10-14 / s5-14), clearing the candidacy bar in 3 of 4 sets.
      - About 100 trades per val window, against about 600 for the leading candidate.
    - **Why it is an exception, stated openly:**
      - The pre-declared W10 rule excludes it, because `technical` without dropout was *worse* than its parent.
      - It was selected as the best of 8 comparisons on a fold set that has been reused many times, so its wf3 numbers are optimistic.
      - It is declared by an explicit decision, not by the W10 rule.
    - **Still open, as for the leading candidate:** the number of seeds and which seeds, fixed with the final list.
  - **FINAL LIST (fixed after W11, before any cf3 data is downloaded or any cf3 run):**

    | | Config | Variant |
    |---|---|---|
    | **A** (leading) | `configs/dqn_dueling_gamma0999.yaml` | **10-seed vote ensemble of the final weights, seeds 0–9**, 300k steps |
    | **B** (declared extra) | `configs/dqn_dueling_gamma0999_clip5_drop02_tech.yaml` | **10-seed vote ensemble of the final weights, seeds 0–9**, 300k steps |

    - Each cf3 fold trains on the 1 year before its val window (`data.train_years` 1), exactly as on wf3. The fold set is `configs/folds/cf3.yaml` (the table above).
    - The third slot is deliberately left empty: every extra candidate raises the chance that one passes by luck.
    - 10 seeds, because in W7 5-seed ensembles swung by up to about 26 points between seed sets. Seeds 0–9 are fixed here, so no seed set is chosen after the results.
  - **Final-agent decision rule (fixed with the list, applied mechanically):**
    1. **Pass:** a candidate passes only if Rule 1 and Rule 2 below both hold for its vote ensemble.
    2. **Exactly one passes:** it becomes the final agent.
    3. **Both pass:** the one with the higher mean excess over c1–c3. If the two are within 1 percentage point, **A** (the simpler config with the longer track record).
    4. **Neither passes (fallback):** **A** is submitted anyway as an *unconfirmed* agent, and this is stated plainly in the presentation.
    5. **Final training:** the final agent is retrained with `src/final.py` on 2025-08-17 → 2026-08-17 with the same config, seeds 0–9, vote, 300k steps. Then there is exactly one `src/run_eval.py` run.
    6. **After the cf3 results:** nothing is tuned, added or re-selected.
  - **CONFIRMATION RESULT (cf3, run at 928ef37; `results/cf3_confirmation.md`): both candidates FAIL, so case 4 applies. The final agent is A (Dueling + γ 0.999, 10-seed vote, seeds 0–9), submitted as UNCONFIRMED.**

    | | c1 | c2 | c3 | Mean | Rule 1 (> always-flat +16.1%) | Rule 2 (> 0 in ≥ 2/3) |
    |---|---|---|---|---|---|---|
    | Market (buy & hold) | −7.7% | −19.2% | −21.3% | −16.1% | | |
    | Always-flat excess | +7.7% | +19.2% | +21.3% | +16.1% | | |
    | **A** vote excess | −38.4% | +41.5% | −10.7% | −2.5% | fails | fails (1/3) |
    | **B** vote excess | −24.1% | −14.6% | −20.4% | −19.7% | fails | fails (0/3) |

    - **cf3 was a falling market:** BTC fell in all three windows (−16% on average), so staying flat beat buy & hold by 16 points. Neither agent came close.
    - **A** is very unstable from fold to fold (+41.5% in c2, −38.4% in c1, with 1,094 trades and a 52% drawdown). Its single seeds average +2.3%.
    - **B**, the best config on wf3, is negative in every fold (single seeds −7.7% on average), even though it trades little (221 trades per fold). Its wf3 advantage did not carry over. This fits the warning recorded when it was declared: it was the best of 8 comparisons on reused folds.
    - Nothing is tuned or re-selected after these results (rule 6).
  - At most **3**, each fully specified in advance: the config file, seeds, ensemble type (e.g. 10-seed mean-Q of final weights) and training steps. They are written into this file with a commit hash *before* the run.
  - Nothing is tuned after the cf3 results are seen.
- **Decision rule, for each candidate on its pre-declared variant (final weights or ensemble):**
  - **Rule 1:** mean val excess return over c1–c3 **>** always-flat's mean excess over c1–c3. Always-flat's excess per fold is −(market return of that fold).
  - **Rule 2:** val excess return **> 0** (i.e. beats buy & hold) in **at least 2 of the 3** folds.
  - A candidate **passes only if both rules hold**.
  - All candidates are reported, pass or fail.
  - If no candidate passes, we report that. The fallback choice of the final agent is decided before the confirmation run and written here.
- **The eval period (2026-08-17 → 2026-09-17) stays untouched.** It is run exactly once, at the very end, with the final agent and the notebook's unmodified `evaluate_agent`.

## Results so far (val, 5 seeds, seed-paired vs parent)

### Algorithm (parent `dqn_baseline`), run e66af09
| Config | Final excess | Final Sharpe | Best excess | Best Sharpe | Train − val Sharpe gap (final) |
|---|---|---|---|---|---|
| dqn_baseline | +5.4 ± 7.9% | 0.16 ± 1.04 | +22.3 ± 3.3% | 2.32 ± 0.50 | 10.3 ± 1.5 |
| dqn_double | −2.7 ± 13.2% (0/5 seeds better) | −1.11 ± 1.97 | +20.7 ± 5.6% | 2.53 ± 1.03 | 14.8 ± 2.5 |
| **dqn_dueling** | **+12.1 ± 6.3% (5/5 better)** | **0.93 ± 0.72** | +25.3 ± 6.1% | 2.92 ± 0.53 | 9.6 ± 1.6 |

- **W4 is not supported for Double DQN:** it is worse on final weights on every seed.
- **Dueling becomes the new parent.** (Superseded by W6: under walk-forward, Dueling is worse than the baseline.)

### W5 and hyperparameters (parent `dqn_dueling`), run b74faa1
"Better" counts the seeds where final val excess return beats `dqn_dueling` on the same seed.

| Config (one change) | Final excess | Δ vs parent (paired) | Better | Final Sharpe | Best excess | Train − val gap (final) | Final trades |
|---|---|---|---|---|---|---|---|
| dqn_dueling (parent) | +12.1 ± 6.3% | — | — | 0.93 ± 0.72 | +25.3 ± 6.1% | 9.6 ± 1.6 | 702 |
| train_start 2 years earlier | −1.3 ± 7.3% | −13.4 ± 12.6 | 1/5 | −0.81 ± 1.37 | +28.0 ± 19.5% | 4.8 ± 1.1 | 701 |
| train_start 4 years earlier¹ | −5.3 ± 19.1% | −17.4 ± 21.9 | 1/5 | −1.27 ± 2.79 | +16.1 ± 8.4% | 2.3 ± 3.2 | 648 |
| max_episode_duration 168 | −9.3 ± 14.7% | −21.3 ± 17.5 | 0/5 | −1.76 ± 2.14 | +27.5 ± 22.8% | 9.2 ± 3.1 | 780 |
| max_episode_duration 720 | −12.4 ± 10.2% | −24.5 ± 14.2 | 0/5 | −2.31 ± 1.42 | +22.1 ± 11.9% | 11.6 ± 2.0 | 746 |
| total_steps 100k | +6.6 ± 13.3% | −5.4 ± 13.0 | 2/5 | 0.27 ± 1.91 | +20.3 ± 9.5% | 1.4 ± 2.3 | 817 |
| positions [0, 1] | +5.4 ± 4.1% | −6.7 ± 4.2 | 1/5 | 0.42 ± 1.11 | +13.5 ± 6.7% | 7.5 ± 1.8 | 514 |
| positions [−1, 0, 1] | +2.1 ± 8.1% | −9.9 ± 6.6 | 0/5 | −0.53 ± 1.69 | +21.8 ± 6.3% | 14.1 ± 1.7 | 659 |
| γ 0.9 | +1.3 ± 25.4% | −10.8 ± 23.7 | 2/5 | −0.24 ± 3.18 | **+33.7 ± 5.9%** | 11.1 ± 2.3 | 727 |
| γ 0.95 | −6.2 ± 9.5% | −18.2 ± 7.4 | 0/5 | −1.32 ± 1.17 | +24.5 ± 10.0% | 11.4 ± 2.0 | 744 |
| γ 0.999 | +7.9 ± 19.3% | −4.2 ± 20.6 | 3/5 | 0.34 ± 2.19 | +30.0 ± 10.2% | 7.4 ± 3.4 | 717 |
| lr 3e-5 | +4.4 ± 8.6% | −7.7 ± 11.7 | 2/5 | −0.03 ± 1.14 | +26.4 ± 9.5% | 7.6 ± 2.8 | 855 |
| lr 3e-4 | −15.3 ± 13.6% | −27.3 ± 11.7 | 0/5 | −2.98 ± 2.45 | +20.4 ± 5.3% | 18.0 ± 4.7 | 640 |
| lr 1e-3 | +8.3 ± 6.0% | −3.8 ± 11.9 | 2/5 | 0.67 ± 0.92 | +19.3 ± 15.6% | 4.5 ± 3.3 | **36** |

¹ The 4-year history includes one filled hour (2023-03-24 13:00 UTC, a Binance outage), noted in each run's summary.

**Reading:**
- **No single change beats `dqn_dueling` on final weights.** The closest, lr 1e-3, γ 0.999 and 100k steps, are within noise of it.
- **W5 memorisation goes down but val does not improve.** Less training on the same path (100k steps), more history (2 or 4 years) and lr 1e-3 cut the train − val Sharpe gap from 9.6 to 1.4–4.8, but none of them improves val. Lower memorisation alone is not enough.
- **Random sub-episodes (168 h or 720 h) clearly hurt** (0/5 better).
- **lr 3e-4 and γ 0.95 clearly hurt** (0/5 better).
- **lr 1e-3 learns a low-turnover policy** of 15–57 trades over 1,464 h (vs about 700). That is relevant to W3 and worth keeping in mind for the trade-penalty reward.
- **Long or flat only ([0, 1]) gives the most stable result** (±4.1%), but only around always-flat (+4.3%).
- **γ 0.9 has the best best-checkpoint** (+33.7%) but the noisiest final weights (W1).

**Caveats:**
- These are 13 comparisons on one 2-month val window with 5 seeds, so differences of about ±10 points are within noise.
- The longer-history runs see their train data fewer times in the same 300k steps: 18.7 passes for 2 years and 8.9 for 4 years, against 41 for 1 year. `total_steps` was deliberately left unchanged. They may be under-trained rather than worse.

## Rules for every experiment
- **Parent and change:** each experiment changes **one thing** relative to its parent, which is `dqn_baseline` unless stated. The config's `parent` and `change` fields record this.
- **Seeds:** seeds 0, 1, 2, 3 and 4. Every config uses the same 5 seeds, including the baseline, which was rerun on 5 seeds. Results are reported as mean ± std, for both the best and the final weights.
- **Selection:** checkpoints are selected on val only. The eval period (2026-08-17 → 2026-09-17) is run once, at the very end, for the final agent.
- **Failed experiments:** they stay in `results/experiments.csv` and go into the presentation.
