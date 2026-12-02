# Baseline weaknesses and planned experiments

Baseline: vanilla DQN, `configs/dqn_baseline.yaml` (notebook features, `log_return` reward, positions `[-1, 0, 0.5, 1, 2]`, 300k steps, val eval every 10k steps), seeds 0–2. The run outputs are in `runs/dqn_baseline/` (commit a78eada). All numbers below are on **val** (2026-06-17 → 2026-08-16) unless marked train. The eval period is not used.

| | Best checkpoint (picked on val) | Final weights | Buy & hold | Always flat |
|---|---|---|---|---|
| Val excess return vs market | +23.0 ± 2.3% | +4.5 ± 6.0% | 0.0% | +4.3% |
| Val Sharpe | 2.64 ± 0.31 | 0.03 ± 0.84 | −0.73 | 0 |
| Val trades (1,464 h) | 362 ± 119 | 643 ± 231 | 1 | 0 |
| Share of steps short (−1) | 66–89% | 18–76% | 0% | 0% |

Market context: BTC fell **−44.0%** over the train period (2025-08-17 → 2026-06-16; 7 of 11 months down; peak-to-trough −52.9%) and **−4.3%** over val.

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

## Rules for every experiment
- **Parent and change:** each experiment changes **one thing** relative to its parent, which is `dqn_baseline` unless stated. The config's `parent` and `change` fields record this.
- **Seeds:** seeds 0, 1, 2, 3 and 4. Every config uses the same 5 seeds, including the baseline, which was rerun on 5 seeds. Results are reported as mean ± std, for both the best and the final weights.
- **Selection:** checkpoints are selected on val only. The eval period (2026-08-17 → 2026-09-17) is run once, at the very end, for the final agent.
- **Failed experiments:** they stay in `results/experiments.csv` and go into the presentation.
