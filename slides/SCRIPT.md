# Talk script: DQN trading agent on BTC/USDT 1h

**The whole presentation is 10:00.** The spoken part is planned at **8:10**, which leaves **1:50** for the Ryan ↔ Adrian handovers, pointing at figures and slipping. If you run long, cut the lines marked *(cut if late)*.

Each slide has:
- **Say:** the script to speak;
- **Explain:** for you only: how to read the slide;
- **If asked:** short answers for Q&A.

Ryan: slides 1–3, 5, 7, 11, 14. Adrian Ravas: slides 4, 6, 8–10, 12, 13.

| Slide | Who | Time | Running total |
|---|---|---|---|
| 1 Title | Ryan | 0:10 | 0:10 |
| 2 Problem & env | Ryan | 0:40 | 0:50 |
| 3 Data | Ryan | 0:30 | 1:20 |
| 4 Why DQN | Adrian | 0:35 | 1:55 |
| 5 Baselines | Ryan | 0:40 | 2:35 |
| 6 Best vs final | Adrian | 0:35 | 3:10 |
| 7 W1–W5 | Ryan | 0:40 | 3:50 |
| 8 One change at a time | Adrian | 0:35 | 4:25 |
| 9 Walk-forward | Adrian | 0:45 | 5:10 |
| 10 Ensembles | Adrian | 0:40 | 5:50 |
| 11 W8–W10 | Ryan | 0:40 | 6:30 |
| 12 Final comparison | Adrian | 0:40 | 7:10 |
| 13 Eval | Adrian | 0:20 | 7:30 |
| 14 Conclusions | Ryan | 0:40 | 8:10 |

At rehearsal: if you're past **4:00 at slide 8** or **7:00 at slide 13**, start cutting.

---

## 1. Title (Ryan, 0:10)

**Say:** "We trained a DQN agent to trade Bitcoin every hour. Does it beat buying and holding, or simply staying out of the market?"

---

## 2. The problem and the environment (Ryan, 0:40)

**Say:**
"Hourly BTC candles from Binance. Every hour the agent picks one of five positions, from short to two-times long. Each change costs a 0.01% fee, and its reward is the hourly log return.
Train is ten months, and the market fell 44%. Validation is two months, down 4%. The eval month has never been touched; we run it once, at the end."

**Explain:** positions `[-1, 0, 0.5, 1, 2]`. Observation = 5 normalised features of the last candle + 2 position features. The −44% train market is the key context for everything after.

**If asked:** *Why log return?* It's the env default and adds up over time. Other rewards are implemented but weren't run (backup B4).

---

## 3. The data (Ryan, 0:30)

**Say:**
"Price on a log scale. Blue is train: seven of eleven months down, a 53% drop from peak to trough. Orange is validation. The grey windows are the extra validation windows we use later. What the agent learns in a falling market may not hold in a different one."

**Explain:** the table under the chart gives return, volatility and drawdown per period.

---

## 4. Why DQN (Adrian, 0:35)

**Say:**
"Five discrete positions, so a network with one Q-value per position fits naturally. Replay lets us reuse our one year of data many times. We also tested Double DQN, against Q overestimation, and a Dueling head. And from day one we report the best checkpoint and the final weights, over several seeds."

**Explain:** baseline = vanilla DQN, [128, 128], lr 1e-4, γ 0.99, 300k steps, a val check every 10k steps (30 checkpoints).

**If asked:** *Why not PPO?* Discrete actions and replay efficiency on limited data.

---

## 5. Baselines (Ryan, 0:40)

**Say:**
"All numbers are excess return over buy and hold. In a falling market, doing nothing wins: always flat is plus 4.3% on val. A moving-average crossover makes 21% on train but loses on val. Random loses.
Our baseline DQN: best checkpoint plus 22%, final weights only plus 5.4%, barely above doing nothing. So the real bar is always flat, not zero."

**Explain:** excess = portfolio − buy & hold, so buy & hold ≈ 0 and always flat = −(market return).

---

## 6. Best vs final (Adrian, 0:35)

**Say:**
"Each line is one seed. Left, the best of 30 evaluations: about 22%. Right, the final weights: 5.4%, and one seed is negative. The best checkpoint is the luckiest of 30 noisy draws, scored on the data used to pick it. From here on, we judge on final weights."

**Explain:** dashed = always flat (+4.3%), dotted = buy & hold (0).

---

## 7. Weaknesses W1–W5 (Ryan, 0:40)

**Say:**
"Five weaknesses. W1 and W4, you just saw. W2: the agent is short most of the time, because it learned in a falling market. W3: it overtrades, hundreds of trades in two months. W5: it memorises. Train Sharpe 7 to 12, validation around 0 to 3. Each weakness became one hypothesis, tested with one change."

**Explain:** the table is the 3-seed numbers (+23.0% / +4.5%), not the 5-seed ones on slides 5–6, so don't read the table's numbers out.

**If asked:** *Is the short bias bad?* Partly seed-specific: with 5 seeds, two were mostly long.

---

## 8. One change at a time (Adrian, 0:35)

**Say:**
"Double DQN was worse on every seed. Dueling looked best on our validation window, at plus 12%. Then 13 one-change experiments against it: longer history, fewer steps, gammas, learning rates. None beat it. Each grey dot is one seed; most straddle zero. It's noise."

**Explain:** x-axis = difference vs the parent in percentage points; diamond = mean.

---

## 9. Walk-forward (Adrian, 0:45)

**Say:**
"So we stopped trusting one window. Walk-forward: three folds, each trained on the year before a two-month window, with markets of plus 9, minus 12 and minus 4%.
The winner collapsed. Same window, two more months of training, and Dueling went from plus 12% to minus 15%. No single config reliably beat always flat, which averages plus 2.5%."

**Explain:** 3 folds × 5 seeds. The folds share training data, so they aren't fully independent.

---

## 10. Ensembles (Adrian, 0:40)

**Say:**
"Seeds disagree, so we let several seeds vote. The baseline's first ensemble showed plus 17%, but new seeds gave minus 11 and minus 15: luck.
One config held up: Dueling with gamma 0.999 and a majority vote, plus 5 to 11% across four seed sets, against 2.5% for always flat. That's our leading candidate."

**Explain:** vote = majority of the seeds' actions; mean-Q = average Q-values. Seed sets: s0-4, s5-9, s10-14, s5-14.

---

## 11. W8–W10 (Ryan, 0:40)

**Say:**
"Showing the agent the last 24 or 72 hours made it worse: more trades, more memorising. Regularising reduced memorisation but didn't improve validation, though dropout cut trades from 600 to 74. W10, new compact features, is still running.
*(cut if late)* And two of our five features are perfectly anti-correlated, so the agent really sees four."

**Explain:** less memorisation alone doesn't create an edge. ρ = −1 because each candle opens at the previous close.

---

## 12. Final comparison (Adrian, 0:40)

**Say:**
"Middle panel, walk-forward: the baseline's vote ensembles average minus 15%, our candidate plus 7.8%, always flat plus 2.5%. But we chose the candidate on these folds, so it gets one clean confirmation on three unused windows, with a pass rule written in advance. That's pending."

**Explain:** pass rule = mean excess > always flat AND positive in ≥ 2 of 3 folds (backup B9).

---

## 13. Eval (Adrian, 0:20)

**Say:** "The eval month runs exactly once, final agent and every baseline. It's pending; we haven't touched it."

**Explain:** once `eval/eval_log.json` says `complete`, put the real number here, whatever it is.

---

## 14. Conclusions (Ryan, 0:40)

**Say:**
"Three lessons. The bar is always flat, not zero, and the best checkpoint overstates skill. Seed variance dominates, so one window or one seed can't rank anything. And less memorisation doesn't create signal on its own.
Limits: our confirmation windows were in earlier training data, we made many comparisons on the same folds, it's one asset, and one eval month. Thank you."

---

## Backup (Q&A only, not in the 10 minutes)

| Slide | Use it when asked about |
|---|---|
| B1 Data pipeline | leakage, causal features, train-only normalisation |
| B2 Feature sets and clip | the W10 feature sets, why clip ±5 |
| B3 Correlations | the ρ = −1 feature pair |
| B4 Rewards | alternatives to log return |
| B5 Metrics | excess return and Sharpe definitions |
| B6 Per-fold table | "show me the folds" |
| B7 Seed variance | "how noisy is it?" |
| B8 Hypothesis list | "what else did you try?" |
| B9 cf3 protocol | "how will you confirm the candidate?" |
