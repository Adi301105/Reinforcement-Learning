# Seed ensembles vs single seeds (wf3)

Final weights, val. Excess = portfolio − buy & hold return; always-flat excess = −market.

## Reference

| | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| market (buy & hold) | +9.1% | -12.4% | -4.3% | -2.5% |
| always-flat excess | -9.1% | +12.4% | +4.3% | +2.5% |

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

## dqn_dueling_gamma0999_rexcess

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -10.8% ± 20.2 | -47.7% | +28.6% | -21.6% (n=5) | -4.7% (n=5) | -6.1% (n=5) | 23.5 pp | -0.34 ± 2.17 | 779 |
| fold 2 | 15 | -3.9% ± 19.4 | -28.2% | +44.3% | -11.7% (n=5) | +7.9% (n=5) | -8.0% (n=5) | 21.6 pp | -2.39 ± 3.11 | 712 |
| fold 3 | 15 | -2.1% ± 13.3 | -22.9% | +20.8% | +0.6% (n=5) | +0.4% (n=5) | -7.3% (n=5) | 15.6 pp | -0.97 ± 2.06 | 780 |
| mean over folds | 15 | -5.6% ± 8.5 | -19.3% | +12.7% | -10.9% (n=5) | +1.2% (n=5) | -7.2% (n=5) | 9.7 pp | -1.24 ± 1.31 | 757 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | +23.5% (+2.17, 791) | -12.1% (-3.00, 745) | -6.4% (-1.16, 577) | +1.7% (-0.67, 704) |
| s0-4 vote | -7.5% (+0.15, 936) | -16.8% (-3.91, 785) | +2.6% (-0.17, 693) | -7.2% (-1.31, 805) |
| s5-9 mean_q | +10.9% (+2.06, 818) | +6.6% (-0.76, 350) | -5.9% (-1.66, 544) | +3.9% (-0.12, 571) |
| s5-9 vote | +2.8% (+1.18, 823) | +13.9% (+0.19, 452) | -0.7% (-0.78, 584) | +5.3% (+0.20, 620) |
| s10-14 mean_q | -19.6% (-1.11, 623) | -11.9% (-2.45, 210) | -7.9% (-1.38, 473) | -13.1% (-1.65, 435) |
| s10-14 vote | -7.7% (+0.14, 659) | -9.9% (-2.40, 349) | +3.2% (-0.12, 490) | -4.8% (-0.79, 499) |
| s5-14 mean_q | +31.7% (+3.22, 598) | +12.9% (+0.06, 298) | -21.8% (-4.14, 431) | +7.6% (-0.29, 442) |
| s5-14 vote | -23.7% (-1.54, 602) | +23.0% (+1.17, 328) | -7.8% (-1.76, 433) | -2.8% (-0.71, 454) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +45.1% | -0.4% | -7.0% | +12.6% | 1/3 | no | no |
| s0-4 vote | +14.1% | -5.1% | +2.0% | +3.7% | 1/3 | no | no |
| s5-9 mean_q | +15.6% | -1.4% | -6.3% | +2.7% | 2/3 | yes | yes |
| s5-9 vote | +7.5% | +5.9% | -1.1% | +4.1% | 2/3 | yes | yes |
| s10-14 mean_q | -13.4% | -3.8% | -0.6% | -6.0% | 0/3 | no | no |
| s10-14 vote | -1.5% | -1.8% | +10.5% | +2.4% | 1/3 | no | no |
| s5-14 mean_q | +37.1% | +13.0% | -18.3% | +10.6% | 2/3 | yes | yes |
| s5-14 vote | -18.2% | +23.1% | -4.3% | +0.2% | 1/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 12.6 pp | 43.1 pp | 30.5 pp | 28.7 pp | 8.1 pp | 23.5 pp | 16.9 pp |
| mean_q | fold 2 | 18.6 pp | 0.2 pp | 18.4 pp | 12.4 pp | 25.0 pp | 21.6 pp | 19.6 pp |
| mean_q | fold 3 | 0.5 pp | 1.6 pp | 2.1 pp | 1.4 pp | 15.4 pp | 15.6 pp | 0.2 pp |
| mean_q | mean over folds | 2.2 pp | 14.8 pp | 17.0 pp | 11.3 pp | 5.9 pp | 9.7 pp | 12.1 pp |
| vote | fold 1 | 10.3 pp | 0.2 pp | 10.5 pp | 7.0 pp | 16.2 pp | 23.5 pp | 16.9 pp |
| vote | fold 2 | 30.7 pp | 6.9 pp | 23.7 pp | 20.4 pp | 39.8 pp | 21.6 pp | 19.6 pp |
| vote | fold 3 | 3.3 pp | 0.6 pp | 3.9 pp | 2.6 pp | 10.4 pp | 15.6 pp | 0.2 pp |
| vote | mean over folds | 12.6 pp | 2.4 pp | 10.1 pp | 8.4 pp | 4.4 pp | 9.7 pp | 12.1 pp |

## dqn_dueling_gamma0999_rtrade

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -7.5% ± 15.1 | -40.5% | +14.4% | -3.0% (n=5) | -10.5% (n=5) | -9.1% (n=5) | 16.9 pp | +0.20 ± 1.50 | 610 |
| fold 2 | 15 | -2.4% ± 15.2 | -32.7% | +28.2% | +1.1% (n=5) | +2.2% (n=5) | -10.4% (n=5) | 17.5 pp | -2.13 ± 2.24 | 586 |
| fold 3 | 15 | -5.9% ± 12.1 | -27.3% | +18.7% | -11.3% (n=5) | +3.9% (n=5) | -10.4% (n=5) | 13.9 pp | -1.40 ± 1.73 | 435 |
| mean over folds | 15 | -5.3% ± 7.4 | -18.6% | +9.9% | -4.4% (n=5) | -1.5% (n=5) | -10.0% (n=5) | 8.5 pp | -1.11 ± 0.88 | 544 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | +29.9% (+3.04, 458) | -1.5% (-2.08, 230) | -20.8% (-3.57, 169) | +2.6% (-0.87, 286) |
| s0-4 vote | +22.9% (+2.57, 494) | +14.0% (+0.22, 322) | +5.7% (+0.17, 225) | +14.2% (+0.99, 347) |
| s5-9 mean_q | +15.4% (+2.20, 359) | +1.1% (-1.55, 267) | -3.3% (-1.09, 339) | +4.4% (-0.14, 322) |
| s5-9 vote | +20.2% (+2.60, 448) | -4.9% (-2.52, 353) | -14.6% (-2.73, 470) | +0.2% (-0.88, 424) |
| s10-14 mean_q | -13.4% (-0.52, 273) | -8.1% (-2.19, 455) | -16.2% (-2.52, 183) | -12.6% (-1.74, 304) |
| s10-14 vote | -12.3% (-0.37, 372) | +4.1% (-0.84, 529) | -18.5% (-2.47, 182) | -8.9% (-1.23, 361) |
| s5-14 mean_q | -11.1% (-0.22, 215) | +5.2% (-0.87, 277) | -3.5% (-0.91, 284) | -3.1% (-0.67, 259) |
| s5-14 vote | +13.3% (+2.15, 330) | +22.8% (+1.13, 442) | +3.7% (-0.06, 316) | +13.3% (+1.08, 363) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +33.0% | -2.6% | -9.5% | +7.0% | 1/3 | no | yes |
| s0-4 vote | +25.9% | +13.0% | +17.0% | +18.6% | 3/3 | yes | yes |
| s5-9 mean_q | +25.9% | -1.0% | -7.2% | +5.9% | 2/3 | yes | yes |
| s5-9 vote | +30.7% | -7.1% | -18.5% | +1.7% | 1/3 | no | no |
| s10-14 mean_q | -4.3% | +2.3% | -5.8% | -2.6% | 0/3 | no | no |
| s10-14 vote | -3.2% | +14.5% | -8.1% | +1.1% | 1/3 | no | no |
| s5-14 mean_q | -1.3% | +9.3% | -0.2% | +2.6% | 1/3 | no | no |
| s5-14 vote | +23.1% | +26.9% | +7.0% | +19.0% | 3/3 | yes | yes |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 14.5 pp | 43.3 pp | 28.8 pp | 28.9 pp | 41.0 pp | 16.9 pp | 7.5 pp |
| mean_q | fold 2 | 2.7 pp | 6.6 pp | 9.2 pp | 6.2 pp | 6.7 pp | 17.5 pp | 1.1 pp |
| mean_q | fold 3 | 17.4 pp | 4.5 pp | 12.9 pp | 11.6 pp | 17.3 pp | 13.9 pp | 15.2 pp |
| mean_q | mean over folds | 1.8 pp | 15.1 pp | 17.0 pp | 11.3 pp | 5.7 pp | 8.5 pp | 2.9 pp |
| vote | fold 1 | 2.7 pp | 35.2 pp | 32.6 pp | 23.5 pp | 9.6 pp | 16.9 pp | 7.5 pp |
| vote | fold 2 | 18.9 pp | 9.9 pp | 9.0 pp | 12.6 pp | 8.8 pp | 17.5 pp | 1.1 pp |
| vote | fold 3 | 20.3 pp | 24.2 pp | 3.9 pp | 16.1 pp | 1.9 pp | 13.9 pp | 15.2 pp |
| vote | mean over folds | 14.0 pp | 23.1 pp | 9.2 pp | 15.4 pp | 0.9 pp | 8.5 pp | 2.9 pp |

## dqn_dueling_gamma0999_rdd

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -9.5% ± 11.8 | -27.3% | +12.7% | -4.7% (n=5) | -12.1% (n=5) | -11.7% (n=5) | 13.4 pp | -0.08 ± 1.46 | 673 |
| fold 2 | 15 | +2.9% ± 11.9 | -22.6% | +18.3% | +6.3% (n=5) | -2.5% (n=5) | +4.9% (n=5) | 13.1 pp | -1.60 ± 2.01 | 680 |
| fold 3 | 15 | +2.0% ± 10.0 | -14.8% | +17.8% | +3.0% (n=5) | +4.4% (n=5) | -1.5% (n=5) | 11.7 pp | -0.35 ± 2.00 | 665 |
| mean over folds | 15 | -1.5% ± 5.9 | -15.8% | +5.7% | +1.6% (n=5) | -3.4% (n=5) | -2.8% (n=5) | 6.6 pp | -0.68 ± 0.97 | 673 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -14.4% (-1.04, 281) | +16.2% (+0.98, 565) | +1.4% (-0.84, 350) | +1.1% (-0.30, 399) |
| s0-4 vote | -4.9% (+0.66, 531) | +9.7% (-0.57, 900) | -1.3% (-1.49, 453) | +1.2% (-0.47, 628) |
| s5-9 mean_q | -5.2% (+0.72, 487) | +14.0% (+0.36, 413) | +14.1% (+3.38, 175) | +7.7% (+1.49, 358) |
| s5-9 vote | -10.6% (-0.25, 488) | +16.3% (+0.69, 546) | +2.9% (-0.42, 280) | +2.9% (+0.01, 438) |
| s10-14 mean_q | -8.6% (+0.10, 412) | -4.1% (-3.13, 589) | +6.9% (+0.73, 666) | -1.9% (-0.77, 556) |
| s10-14 vote | -22.3% (-2.18, 525) | +5.9% (-1.08, 856) | -3.3% (-1.45, 704) | -6.6% (-1.57, 695) |
| s5-14 mean_q | -11.9% (-0.53, 396) | +8.5% (-0.87, 411) | +10.2% (+2.22, 323) | +2.3% (+0.28, 377) |
| s5-14 vote | -11.5% (-0.38, 468) | +14.4% (+0.37, 573) | -2.8% (-2.14, 539) | -0.0% (-0.72, 527) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -9.8% | +9.9% | -1.7% | -0.5% | 2/3 | yes | no |
| s0-4 vote | -0.2% | +3.4% | -4.3% | -0.4% | 1/3 | no | no |
| s5-9 mean_q | +6.9% | +16.6% | +9.7% | +11.1% | 2/3 | yes | yes |
| s5-9 vote | +1.5% | +18.8% | -1.5% | +6.3% | 2/3 | yes | yes |
| s10-14 mean_q | +3.1% | -9.0% | +8.4% | +0.8% | 1/3 | no | no |
| s10-14 vote | -10.6% | +1.0% | -1.8% | -3.8% | 1/3 | no | no |
| s5-14 mean_q | -0.0% | +7.3% | +8.8% | +5.4% | 2/3 | yes | no |
| s5-14 vote | +0.4% | +13.2% | -4.3% | +3.1% | 1/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 9.3 pp | 5.9 pp | 3.4 pp | 6.2 pp | 2.5 pp | 13.4 pp | 7.4 pp |
| mean_q | fold 2 | 2.2 pp | 20.3 pp | 18.1 pp | 13.5 pp | 7.7 pp | 13.1 pp | 8.8 pp |
| mean_q | fold 3 | 12.7 pp | 5.5 pp | 7.2 pp | 8.5 pp | 8.8 pp | 11.7 pp | 1.3 pp |
| mean_q | mean over folds | 6.6 pp | 3.0 pp | 9.6 pp | 6.4 pp | 1.2 pp | 6.6 pp | 5.0 pp |
| vote | fold 1 | 5.7 pp | 17.4 pp | 11.7 pp | 11.6 pp | 6.6 pp | 13.4 pp | 7.4 pp |
| vote | fold 2 | 6.6 pp | 3.8 pp | 10.4 pp | 6.9 pp | 4.7 pp | 13.1 pp | 8.8 pp |
| vote | fold 3 | 4.2 pp | 2.0 pp | 6.2 pp | 4.1 pp | 1.6 pp | 11.7 pp | 1.3 pp |
| vote | mean over folds | 1.7 pp | 7.7 pp | 9.4 pp | 6.3 pp | 1.2 pp | 6.6 pp | 5.0 pp |
