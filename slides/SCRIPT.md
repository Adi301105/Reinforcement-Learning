# Talk script: DQN trading agent on BTC/USDT 1h

**The whole presentation is 10:00.** The spoken part is planned at **8:30**, which leaves **1:30** for the Ryan ↔ Adrian handovers, pointing at figures and slipping. If you run long, cut the lines marked *(cut if late)*.

Each slide has:
- **Say:** the script to speak;
- **Explain:** for you only: how to read the slide;
- **If asked:** short answers for Q&A.

Ryan: slides 1-3, 5, 7, 11, 14. Adrian Ravas: slides 4, 6, 8-10, 12, 13.

| Slide | Who | Time | Running total |
|---|---|---|---|
| 1 Title | Ryan | 0:10 | 0:10 |
| 2 Problem & env | Ryan | 0:40 | 0:50 |
| 3 Data | Ryan | 0:30 | 1:20 |
| 4 Why DQN | Adrian | 0:35 | 1:55 |
| 5 Baselines | Ryan | 0:40 | 2:35 |
| 6 Best vs final | Adrian | 0:35 | 3:10 |
| 7 W1-W5 | Ryan | 0:40 | 3:50 |
| 8 One change at a time | Adrian | 0:35 | 4:25 |
| 9 Walk-forward | Adrian | 0:45 | 5:10 |
| 10 Ensembles | Adrian | 0:40 | 5:50 |
| 11 W8-W11 | Ryan | 0:40 | 6:30 |
| 12 Confirmation (cf3) | Adrian | 0:40 | 7:10 |
| 13 Eval | Adrian | 0:40 | 7:50 |
| 14 Conclusions | Ryan | 0:40 | 8:30 |

At rehearsal: if you're past **4:00 at slide 8** or **7:15 at slide 13**, start cutting.

---

## 1. Title (Ryan, 0:10)

**Say:** "We trained a DQN agent to trade Bitcoin every hour. Does it beat buying and holding, or simply staying out of the market?"

---

## 2. The problem (Ryan, 0:40)
**Say:**
"The problem: can a reinforcement learning agent trade Bitcoin every hour and make more than two simple strategies, buying and holding, or staying out of the market? Follow the loop. Every hour the agent picks one of five positions, from short to two-times long. The market charges a 0.01% fee per change and sends back the hourly log return as reward, plus the next observation.
Train is ten months, and the market fell 44%. Validation is two months, down 4%. The eval month has never been touched; we run it once, at the end."

**Explain:** the diagram is the RL loop: action = position in `[-1, 0, 0.5, 1, 2]`; observation = 5 normalised features of the last candle + 2 position features. The −44% train market is the key context for everything after.

**If asked:** *Why log return?* It's the env default and adds up over time. Three other rewards were tested in W11 (backup B9).

---

## 3. The data (Ryan, 0:30)

**Say:**
"Price on a log scale. Blue is train: seven of eleven months down, a 53% drop from peak to trough. Orange is validation. The grey windows are the extra validation windows we use later. What the agent learns in a falling market may not hold in a different one."

**Explain:** the table under the chart gives return, volatility and drawdown per period.

---

## 4. Why DQN (Adrian, 0:35)
**Say:**
"The network reads seven inputs and gives one Q-value per position, so five discrete positions fit DQN naturally. The replay buffer lets us reuse our one year of data many times. We also tested Double DQN, against Q overestimation, and the Dueling head, in orange: it splits how good the current state is from how much better each position is. And from day one we report the best checkpoint and the final weights, over several seeds."

**Explain:** baseline = vanilla DQN, hidden [128, 128], lr 1e-4, γ 0.99, 300k steps, a val check every 10k steps (30 checkpoints). The orange boxes only exist in the Dueling variant; vanilla DQN goes straight from the second 128 layer to Q.

**If asked:** *Why not PPO?* Discrete actions and replay efficiency on limited data.

---

## 5. Baselines (Ryan, 0:40)
**Say:**
"Light bars are train, dark bars validation, all as excess return over buy and hold. In a falling market, doing nothing wins: always flat is plus 44% on train and plus 4.3% on val. A moving-average crossover makes 21% on train but loses on val. Random loses.
Bottom two bars, our baseline DQN: best checkpoint plus 22%, final weights only plus 5.4%, barely above doing nothing. So the real bar is always flat, not zero."

**Explain:** excess = portfolio − buy & hold, so buy & hold ≈ 0 and always flat = −(market return). Error bars = std over 5 seeds (only random and the DQN have spread).

---

## 6. Best vs final (Adrian, 0:35)

**Say:**
"Each line is one seed. Left, the best of 30 evaluations: about 22%. Right, the final weights: 5.4%, and one seed is negative. The best checkpoint is the luckiest of 30 noisy draws, scored on the data used to pick it. From here on, we judge on final weights."

**Explain:** dashed = always flat (+4.3%), dotted = buy & hold (0).

---

## 7. Weaknesses W1-W5 (Ryan, 0:40)
**Say:**
"Five weaknesses. W1 and W4, you just saw. W2, on the chart: red is the short position, and three of our five seeds are short most of the time, because they learned in a falling market. W3: it overtrades, hundreds of trades in two months. W5: it memorises. Train Sharpe 7 to 12, validation around 0 to 3. Each weakness became one hypothesis, tested with one change."

**Explain:** chart = share of val steps in each position, per seed, best checkpoint (left) and final weights (right). Seeds 0-2 are mostly short (84 / 89 / 66%), seeds 3-4 are not (11 / 33%). The other numbers in the list come from the 3-seed table, so don't read them against slides 5-6.

**If asked:** *Is the short bias bad?* Partly seed-specific: with 5 seeds, two were mostly long.

---

## 8. One change at a time (Adrian, 0:35)

**Say:**
"Double DQN was worse on every seed. Dueling looked best on our validation window, at plus 12%. Then 13 one-change experiments against it: longer history, fewer steps, gammas, learning rates. None beat it. Each grey dot is one seed; most straddle zero. It's noise."

**Explain:** x-axis = difference vs the parent in percentage points; diamond = mean.

---

## 9. Walk-forward (Adrian, 0:45)
**Say:**
"This is every data window we used. The single-window winner collapsed: same window, two more months of training, and Dueling went from plus 12% to minus 15%. So we stopped trusting one window. Walk-forward, in grey: three folds, each trained on the year before a two-month window, with markets of plus 9, minus 12 and minus 4%. The purple windows stay untouched for one final confirmation, and the red eval month for the very end."

**Explain:** light grey = the 1-year training data of each fold; dark grey = wf3 val (all selection); purple = cf3 val (one confirmation run); red line = start of the eval month. The folds share training data, so they aren't fully independent.

---

## 10. Ensembles (Adrian, 0:40)

**Say:**
"Seeds disagree, so we let several seeds vote. The baseline's first ensemble showed plus 17%, but new seeds gave minus 11 and minus 15: luck.
One config held up: Dueling with gamma 0.999 and a majority vote, plus 5 to 11% across four seed sets, against 2.5% for always flat. That's our leading candidate."

**Explain:** vote = majority of the seeds' actions; mean-Q = average Q-values. Seed sets: s0-4, s5-9, s10-14, s5-14.

---

## 11. W8-W11 (Ryan, 0:40)
**Say:**
"This is the whole search on one chart. Each row is one config: the dot is its seeds' average, the diamond its vote ensemble, and the dashed line is always flat. Most dots sit left of it. Showing the agent the last 24 or 72 hours made it worse. Regularising reduced memorisation but didn't improve validation, though dropout cut trades from 600 to 74. Compact features passed only through the time-of-day features, and no alternative reward beat the plain log return.
*(cut if late)* And two of our five features are perfectly anti-correlated, so the agent really sees four."

**Explain:** orange = candidate A (Dueling + γ 0.999), purple = candidate B (+ dropout + `technical`), blue = baseline. B had the best wf3 results, so it was declared as an extra candidate before cf3. "γ.999 wd1e-4" equals its parent exactly (the weight decay was a float32 no-op). ρ = −1 because each candle opens at the previous close.

**If asked:** *Why wasn't `technical` "supported"?* It was better with dropout but worse without; the pre-declared rule excludes a set that is worse in either comparison.

---

## 12. Confirmation on cf3 (Adrian, 0:40)
**Say:**
"On walk-forward, our candidate's vote ensembles averaged plus 7.8%, against 2.5% for always flat. But we chose it on those folds. So we wrote a pass rule down first, then ran it once on the three purple windows. Both candidates failed. The market fell 16% on average there, so doing nothing, the dark bars, was a very high bar, and candidate A, in orange, was positive in only one of three windows. By the protocol, A became the final agent, flagged as unconfirmed."

**Explain:** pass = mean excess > always flat (+16.1%) AND excess > 0 in ≥ 2 of 3 folds. A: −2.5%, 1/3. B: −19.7%, 0/3. "Case 4" of the protocol: neither passes → submit A as unconfirmed. Nothing was tuned afterwards.

**If asked:** *Why submit a failed agent?* The fallback was fixed before the run, so choosing anything else afterwards would be selection on cf3.

---

## 13. Eval (Adrian, 0:40)
**Say:**
"Then the eval month, run once. Bitcoin rose 21%, the green bar. Our agent made 8.1%: it beat staying flat by 8 points, but it lagged buy and hold by 13. It was short 56% of the time and two-times long 40%, about 300 trades. A policy learned in a falling year gave up most of a rising month."

**Explain:** this chart shows portfolio return (what each strategy made), not excess. Mean ± std over 10 episodes, which differ only in the random initial position, so the spread is tiny. Max drawdown 20.3%.

**If asked:** *Random and MA crossover on eval?* Not in the eval outputs; only buy & hold and always flat were run with the agent.

---

## 14. Conclusions (Ryan, 0:40)

**Say:**
"Bottom line: we did not find a robust edge. The agent failed its confirmation, and in a rising eval month it made money but trailed buy and hold. Three lessons. The right benchmark depends on the regime: doing nothing in a falling market, holding in a rising one. Seed variance dominates, so one window or one seed can't rank anything. And less memorisation doesn't create signal on its own.
Limits: our confirmation windows were in earlier training data, we made many comparisons on the same folds, it's one asset, and one eval month. Thank you."

---

## Backup (Q&A only, not in the 10 minutes)

| Slide | Use it when asked about |
|---|---|
| B1 Data pipeline | leakage, causal features, train-only normalisation |
| B2 Returns, B3 Volatility | how different train and val are |
| B4 Feature sets and clip | the W10 feature sets, why clip ±5 |
| B5 Correlations | the ρ = −1 feature pair |
| B6 Learning curves, B7 Equity curves | how the baseline trains and trades |
| B8 W10 features, B9 W11 rewards | the per-seed detail behind slide 11 |
| B10 Walk-forward per fold | "show me the folds" |
| B11 Summary across windows | baseline vs candidate on every window |
| B12 Metrics | excess return and Sharpe definitions |
| B13 Seed variance | "how noisy is it?" |
| B14 Hypothesis list (W1-W11, cf3) | "what else did you try?" |
| B15 cf3 protocol | how the confirmation worked |
