# Final confirmation (cf3): candidates A and B, 10-seed vote ensembles of final weights

Protocol and decision rule fixed in results/hypotheses.md at 928ef37, before any cf3 data was downloaded or run. Runs: runs/cf3/fold<k>/<config>/ (seeds 0-9 + ensemble_final_vote_s0-9). Val only; the eval period (2026-08-17 →) was not touched. Excess = portfolio − buy & hold; always-flat excess = −market.

| Fold | Val window | Buy & hold (market) | Always-flat excess |
|---|---|---|---|
| c1 | 2025-08-17 → 10-17 | -7.7% | +7.7% |
| c2 | 2025-10-17 → 12-17 | -19.2% | +19.2% |
| c3 | 2025-12-17 → 2026-02-17 | -21.3% | +21.3% |
| mean | | -16.1% | +16.1% |

**A: dqn_dueling_gamma0999, 10-seed vote (seeds 0–9), final weights**

| Fold | Excess | Portfolio return | Sharpe | Trades | Max DD | Short share | Single-seed mean excess (seeds >0) |
|---|---|---|---|---|---|---|---|
| c1 | -38.4% | -46.1% | -7.30 | 1094 | 51.6% | 47% | -7.3% (2/10) |
| c2 | +41.5% | +22.3% | +1.87 | 459 | 23.2% | 74% | +13.6% (8/10) |
| c3 | -10.7% | -32.0% | -2.68 | 613 | 45.8% | 15% | +0.6% (6/10) |
| mean | -2.5% | -18.6% | -2.70 | 722 | | | +2.3% |

Rule 1 (mean excess -2.5% > always-flat +16.1%): FAILS. Rule 2 (excess > 0 in ≥2/3 folds: 1/3): FAILS. **FAIL**

**B: dqn_dueling_gamma0999_clip5_drop02_tech, 10-seed vote (seeds 0–9), final weights**

| Fold | Excess | Portfolio return | Sharpe | Trades | Max DD | Short share | Single-seed mean excess (seeds >0) |
|---|---|---|---|---|---|---|---|
| c1 | -24.1% | -31.9% | -3.64 | 168 | 34.9% | 21% | -3.6% (3/10) |
| c2 | -14.6% | -33.8% | -2.66 | 113 | 46.1% | 5% | -9.7% (3/10) |
| c3 | -20.4% | -41.7% | -3.62 | 383 | 46.5% | 51% | -9.9% (2/10) |
| mean | -19.7% | -35.8% | -3.31 | 221 | | | -7.7% |

Rule 1 (mean excess -19.7% > always-flat +16.1%): FAILS. Rule 2 (excess > 0 in ≥2/3 folds: 0/3): FAILS. **FAIL**

Decision: case 4: neither passes -> A, submitted as unconfirmed
