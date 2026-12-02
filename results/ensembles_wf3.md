# Seed ensembles vs single seeds (wf3)

Final weights, val. Excess = portfolio − buy & hold return; always-flat excess = −market.

## Reference

| | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| market (buy & hold) | +9.1% | -12.4% | -4.3% | -2.5% |
| always-flat excess | -9.1% | +12.4% | +4.3% | +2.5% |

## dqn_baseline

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -12.8% ± 22.8 | -38.5% | +38.9% | +2.2% (n=5) | -23.3% (n=5) | -17.4% (n=5) | 26.0 pp | -0.72 ± 2.41 | 902 |
| fold 2 | 15 | -0.2% ± 16.0 | -20.7% | +31.5% | +5.3% (n=5) | +0.6% (n=5) | -6.6% (n=5) | 18.4 pp | -1.81 ± 2.40 | 803 |
| fold 3 | 15 | -5.4% ± 9.9 | -22.2% | +14.7% | -4.9% (n=5) | -12.6% (n=5) | +1.3% (n=5) | 11.4 pp | -1.32 ± 1.41 | 708 |
| mean over folds | 15 | -6.2% ± 10.1 | -19.4% | +15.9% | +0.8% (n=5) | -11.8% (n=5) | -7.6% (n=5) | 11.8 pp | -1.28 ± 1.27 | 804 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | +17.2% (+2.38, 605) | +26.1% (+1.91, 637) | +7.7% (+0.32, 392) | +17.0% (+1.54, 545) |
| s0-4 vote | +6.8% (+1.40, 639) | +13.5% (+0.16, 735) | -5.4% (-0.94, 439) | +5.0% (+0.20, 604) |
| s5-9 mean_q | -14.6% (-0.58, 820) | +7.1% (-0.78, 393) | -26.7% (-5.87, 861) | -11.4% (-2.41, 691) |
| s5-9 vote | -36.6% (-3.08, 884) | -25.5% (-6.58, 640) | -13.3% (-2.81, 917) | -25.1% (-4.16, 814) |
| s10-14 mean_q | -30.1% (-2.24, 826) | -16.1% (-3.21, 794) | +1.6% (-0.33, 496) | -14.9% (-1.93, 705) |
| s10-14 vote | -24.8% (-1.63, 910) | -15.1% (-3.16, 864) | -10.8% (-1.85, 534) | -16.9% (-2.21, 769) |
| s5-14 mean_q | -27.8% (-1.94, 841) | -9.2% (-2.77, 879) | -22.9% (-4.04, 643) | -20.0% (-2.92, 788) |
| s5-14 vote | -40.2% (-3.45, 889) | -18.8% (-4.02, 995) | -13.6% (-2.30, 619) | -24.2% (-3.26, 834) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +15.0% | +20.9% | +12.6% | +16.2% | 3/3 | yes | yes |
| s0-4 vote | +4.6% | +8.3% | -0.5% | +4.1% | 2/3 | yes | yes |
| s5-9 mean_q | +8.7% | +6.5% | -14.1% | +0.4% | 1/3 | no | no |
| s5-9 vote | -13.3% | -26.1% | -0.7% | -13.4% | 0/3 | no | no |
| s10-14 mean_q | -12.8% | -9.5% | +0.3% | -7.3% | 1/3 | no | no |
| s10-14 vote | -7.5% | -8.5% | -12.1% | -9.4% | 0/3 | no | no |
| s5-14 mean_q | -7.5% | -6.2% | -17.2% | -10.3% | 0/3 | no | no |
| s5-14 vote | -19.9% | -15.9% | -8.0% | -14.6% | 0/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 31.7 pp | 47.3 pp | 15.6 pp | 31.6 pp | 45.0 pp | 26.0 pp | 25.5 pp |
| mean_q | fold 2 | 19.0 pp | 42.2 pp | 23.2 pp | 28.1 pp | 35.3 pp | 18.4 pp | 4.6 pp |
| mean_q | fold 3 | 34.4 pp | 6.1 pp | 28.3 pp | 22.9 pp | 30.6 pp | 11.4 pp | 7.7 pp |
| mean_q | mean over folds | 28.4 pp | 31.9 pp | 3.5 pp | 21.3 pp | 37.0 pp | 11.8 pp | 12.6 pp |
| vote | fold 1 | 43.4 pp | 31.6 pp | 11.8 pp | 28.9 pp | 47.0 pp | 26.0 pp | 25.5 pp |
| vote | fold 2 | 39.0 pp | 28.6 pp | 10.4 pp | 26.0 pp | 32.4 pp | 18.4 pp | 4.6 pp |
| vote | fold 3 | 7.9 pp | 5.5 pp | 2.4 pp | 5.3 pp | 8.2 pp | 11.4 pp | 7.7 pp |
| vote | mean over folds | 30.1 pp | 21.9 pp | 8.2 pp | 20.1 pp | 29.2 pp | 11.8 pp | 12.6 pp |

## dqn_dueling_gamma0999

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -9.2% ± 17.2 | -38.4% | +28.0% | -4.1% (n=5) | -13.1% (n=5) | -10.4% (n=5) | 19.7 pp | -0.04 ± 1.75 | 689 |
| fold 2 | 15 | +6.6% ± 22.6 | -22.8% | +48.0% | +7.2% (n=5) | +9.9% (n=5) | +2.7% (n=5) | 26.3 pp | -0.93 ± 2.90 | 608 |
| fold 3 | 15 | -3.2% ± 13.2 | -28.4% | +19.1% | +3.0% (n=5) | -8.7% (n=5) | -3.9% (n=5) | 15.3 pp | -1.16 ± 2.07 | 512 |
| mean over folds | 15 | -1.9% ± 8.9 | -17.6% | +14.4% | +2.0% (n=5) | -4.0% (n=5) | -3.9% (n=5) | 10.4 pp | -0.71 ± 1.14 | 603 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -0.4% (+0.86, 293) | -1.5% (-2.30, 591) | +7.0% (+0.41, 78) | +1.7% (-0.34, 321) |
| s0-4 vote | +9.5% (+1.77, 376) | -4.2% (-2.77, 731) | +9.5% (+0.80, 90) | +5.0% (-0.07, 399) |
| s5-9 mean_q | +9.8% (+1.80, 646) | +19.3% (+0.77, 516) | +3.6% (-0.10, 104) | +10.9% (+0.82, 422) |
| s5-9 vote | +3.7% (+1.19, 855) | +35.2% (+2.37, 596) | -5.5% (-1.61, 196) | +11.1% (+0.65, 549) |
| s10-14 mean_q | -12.2% (-0.29, 695) | -5.7% (-2.22, 700) | +15.9% (+1.16, 293) | -0.7% (-0.45, 563) |
| s10-14 vote | +14.2% (+1.84, 768) | +1.1% (-1.43, 699) | +12.2% (+0.83, 315) | +9.2% (+0.42, 594) |
| s5-14 mean_q | +9.3% (+1.60, 710) | +0.8% (-1.33, 462) | -9.6% (-1.93, 146) | +0.2% (-0.55, 439) |
| s5-14 vote | +20.3% (+2.28, 707) | +10.4% (-0.22, 492) | -12.7% (-2.22, 188) | +6.0% (-0.06, 462) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +3.7% | -8.7% | +4.0% | -0.3% | 1/3 | no | no |
| s0-4 vote | +13.6% | -11.4% | +6.6% | +2.9% | 2/3 | yes | yes |
| s5-9 mean_q | +22.9% | +9.4% | +12.3% | +14.9% | 3/3 | yes | yes |
| s5-9 vote | +16.8% | +25.3% | +3.2% | +15.1% | 2/3 | yes | yes |
| s10-14 mean_q | -1.7% | -8.3% | +19.7% | +3.2% | 1/3 | no | no |
| s10-14 vote | +24.6% | -1.6% | +16.1% | +13.0% | 3/3 | yes | yes |
| s5-14 mean_q | +21.1% | -5.4% | -3.3% | +4.1% | 2/3 | yes | no |
| s5-14 vote | +32.1% | +4.1% | -6.4% | +10.0% | 2/3 | yes | yes |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 10.2 pp | 11.8 pp | 22.0 pp | 14.7 pp | 9.7 pp | 19.7 pp | 9.0 pp |
| mean_q | fold 2 | 20.8 pp | 4.2 pp | 24.9 pp | 16.6 pp | 2.3 pp | 26.3 pp | 2.6 pp |
| mean_q | fold 3 | 3.4 pp | 8.9 pp | 12.3 pp | 8.2 pp | 16.5 pp | 15.3 pp | 11.7 pp |
| mean_q | mean over folds | 9.2 pp | 2.4 pp | 11.6 pp | 7.7 pp | 1.5 pp | 10.4 pp | 6.0 pp |
| vote | fold 1 | 5.8 pp | 4.7 pp | 10.5 pp | 7.0 pp | 10.8 pp | 19.7 pp | 9.0 pp |
| vote | fold 2 | 39.3 pp | 5.3 pp | 34.0 pp | 26.2 pp | 14.6 pp | 26.3 pp | 2.6 pp |
| vote | fold 3 | 15.1 pp | 2.7 pp | 17.7 pp | 11.8 pp | 22.2 pp | 15.3 pp | 11.7 pp |
| vote | mean over folds | 6.2 pp | 4.2 pp | 1.9 pp | 4.1 pp | 1.1 pp | 10.4 pp | 6.0 pp |
