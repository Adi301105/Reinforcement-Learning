Baselines on train and val: mean ± std over seeds [0, 1, 2, 3, 4] (sample std; 0 for deterministic runs). Excess = portfolio - market. Eval not used.

| Split | Baseline | Features | Portfolio | Market | Excess | Sharpe | Max DD | Trades | Time in market |
|---|---|---|---|---|---|---|---|---|---|
| train | buy_and_hold | default | -44.0% ± 0.0% | -44.0% ± 0.0% | -0.0% ± 0.0% | -1.58 ± 0.00 | 52.9% ± 0.0% | 0.8 ± 0.4 | 100.0% ± 0.0% |
| train | always_flat | default | -0.0% ± 0.0% | -44.0% ± 0.0% | +44.0% ± 0.0% | -1.10 ± 0.00 | 0.0% ± 0.0% | 1.0 ± 0.0 | 0.0% ± 0.0% |
| train | random | default | -72.4% ± 15.7% | -44.0% ± 0.0% | -28.4% ± 15.7% | -3.36 ± 1.23 | 77.1% ± 9.2% | 5851.4 ± 59.1 | 80.1% ± 0.3% |
| train | ma_crossover | technical | -23.0% ± 0.0% | -44.0% ± 0.0% | +21.0% ± 0.0% | -1.20 ± 0.00 | 38.2% ± 0.0% | 76.0 ± 0.0 | 45.2% ± 0.0% |
| val | buy_and_hold | default | -4.3% ± 0.0% | -4.3% ± 0.0% | -0.0% ± 0.0% | -0.73 ± 0.00 | 11.8% ± 0.0% | 1.0 ± 0.0 | 100.0% ± 0.0% |
| val | always_flat | default | +0.0% ± 0.0% | -4.3% ± 0.0% | +4.3% ± 0.0% | +0.00 ± 0.00 | 0.0% ± 0.0% | 0.0 ± 0.0 | 0.0% ± 0.0% |
| val | random | default | -14.4% ± 15.7% | -4.3% ± 0.0% | -10.2% ± 15.7% | -2.32 ± 2.46 | 24.2% ± 9.0% | 1167.2 ± 17.4 | 80.4% ± 0.8% |
| val | ma_crossover | technical | -8.9% ± 0.0% | -4.3% ± 0.0% | -4.6% ± 0.0% | -2.64 ± 0.00 | 10.6% ± 0.0% | 16.0 ± 0.0 | 45.5% ± 0.0% |
