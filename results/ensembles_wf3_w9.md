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

## dqn_dueling_gamma0999_hid32x32

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -16.9% ± 15.7 | -42.7% | +23.6% | -24.8% (n=5) | -10.6% (n=5) | -15.2% (n=5) | 17.4 pp | -0.99 ± 1.78 | 667 |
| fold 2 | 15 | -2.5% ± 12.9 | -26.2% | +30.3% | -1.4% (n=5) | +3.8% (n=5) | -10.0% (n=5) | 13.8 pp | -1.97 ± 1.70 | 700 |
| fold 3 | 15 | -6.4% ± 14.0 | -26.2% | +30.1% | -13.9% (n=5) | -6.4% (n=5) | +1.2% (n=5) | 15.5 pp | -1.59 ± 1.86 | 658 |
| mean over folds | 15 | -8.6% ± 8.2 | -22.9% | +7.0% | -13.4% (n=5) | -4.4% (n=5) | -8.0% (n=5) | 9.6 pp | -1.52 ± 1.07 | 675 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -31.7% (-3.40, 556) | +9.6% (-0.39, 541) | -23.5% (-4.84, 647) | -15.2% (-2.88, 581) |
| s0-4 vote | -24.2% (-1.96, 680) | +1.5% (-1.57, 807) | -28.8% (-5.11, 852) | -17.2% (-2.88, 780) |
| s5-9 mean_q | +3.2% (+1.37, 321) | -2.9% (-2.09, 482) | -10.7% (-2.70, 483) | -3.4% (-1.14, 429) |
| s5-9 vote | +11.9% (+2.03, 398) | +12.8% (+0.05, 807) | -4.6% (-1.25, 522) | +6.7% (+0.28, 576) |
| s10-14 mean_q | +1.6% (+0.84, 446) | -6.3% (-1.77, 204) | -22.2% (-3.31, 299) | -9.0% (-1.41, 316) |
| s10-14 vote | +30.1% (+2.75, 548) | -0.9% (-1.21, 246) | -14.5% (-2.19, 359) | +4.9% (-0.22, 384) |
| s5-14 mean_q | -2.2% (+0.68, 254) | -10.9% (-2.71, 455) | +20.1% (+2.17, 193) | +2.3% (+0.05, 301) |
| s5-14 vote | -4.6% (+0.43, 375) | -8.3% (-2.18, 570) | +17.0% (+1.64, 318) | +1.4% (-0.03, 421) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -6.9% | +11.0% | -9.6% | -1.8% | 1/3 | no | no |
| s0-4 vote | +0.6% | +3.0% | -14.9% | -3.8% | 1/3 | no | no |
| s5-9 mean_q | +13.8% | -6.7% | -4.2% | +1.0% | 1/3 | no | no |
| s5-9 vote | +22.6% | +8.9% | +1.9% | +11.1% | 2/3 | yes | yes |
| s10-14 mean_q | +16.8% | +3.7% | -23.4% | -1.0% | 1/3 | no | no |
| s10-14 vote | +45.4% | +9.1% | -15.7% | +12.9% | 1/3 | no | yes |
| s5-14 mean_q | +10.8% | -7.9% | +22.7% | +8.5% | 1/3 | no | no |
| s5-14 vote | +8.3% | -5.2% | +19.6% | +7.6% | 1/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 34.9 pp | 33.3 pp | 1.6 pp | 23.3 pp | 29.6 pp | 17.4 pp | 14.2 pp |
| mean_q | fold 2 | 12.5 pp | 15.9 pp | 3.5 pp | 10.6 pp | 20.5 pp | 13.8 pp | 5.3 pp |
| mean_q | fold 3 | 12.9 pp | 1.3 pp | 11.5 pp | 8.6 pp | 43.6 pp | 15.5 pp | 7.4 pp |
| mean_q | mean over folds | 11.8 pp | 6.2 pp | 5.5 pp | 7.8 pp | 17.5 pp | 9.6 pp | 9.0 pp |
| vote | fold 1 | 36.1 pp | 54.3 pp | 18.2 pp | 36.2 pp | 19.6 pp | 17.4 pp | 14.2 pp |
| vote | fold 2 | 11.2 pp | 2.4 pp | 13.7 pp | 9.1 pp | 9.9 pp | 13.8 pp | 5.3 pp |
| vote | fold 3 | 24.2 pp | 14.4 pp | 9.9 pp | 16.1 pp | 45.8 pp | 15.5 pp | 7.4 pp |
| vote | mean over folds | 23.9 pp | 22.1 pp | 1.8 pp | 15.9 pp | 18.5 pp | 9.6 pp | 9.0 pp |

## dqn_dueling_gamma0999_hid64

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -15.9% ± 17.9 | -48.9% | +31.6% | -10.1% (n=5) | -14.4% (n=5) | -23.2% (n=5) | 19.2 pp | -1.08 ± 1.90 | 738 |
| fold 2 | 15 | -5.3% ± 15.7 | -29.1% | +28.4% | +5.6% (n=5) | -3.3% (n=5) | -18.3% (n=5) | 18.3 pp | -2.35 ± 2.11 | 648 |
| fold 3 | 15 | -3.1% ± 9.3 | -22.1% | +13.9% | -3.6% (n=5) | -2.1% (n=5) | -3.7% (n=5) | 10.5 pp | -1.22 ± 1.40 | 718 |
| mean over folds | 15 | -8.1% ± 10.9 | -29.9% | +11.7% | -2.7% (n=5) | -6.6% (n=5) | -15.1% (n=5) | 12.7 pp | -1.55 ± 1.30 | 701 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -7.3% (+0.16, 625) | -7.2% (-2.63, 420) | -3.0% (-1.47, 678) | -5.8% (-1.31, 574) |
| s0-4 vote | +3.8% (+1.06, 804) | +9.6% (-0.33, 407) | +26.4% (+3.43, 733) | +13.3% (+1.38, 648) |
| s5-9 mean_q | +5.7% (+1.92, 486) | -8.6% (-2.70, 378) | +18.1% (+2.21, 984) | +5.1% (+0.48, 616) |
| s5-9 vote | -5.0% (+0.53, 471) | -0.7% (-1.55, 381) | +5.5% (+0.20, 1072) | -0.1% (-0.27, 641) |
| s10-14 mean_q | -26.7% (-2.52, 816) | -11.8% (-2.70, 700) | +34.2% (+3.00, 893) | -1.4% (-0.74, 803) |
| s10-14 vote | -22.4% (-1.53, 865) | -9.6% (-2.17, 572) | -3.6% (-0.82, 433) | -11.9% (-1.51, 623) |
| s5-14 mean_q | -32.3% (-3.77, 612) | -9.9% (-2.59, 619) | -3.9% (-1.11, 327) | -15.4% (-2.49, 519) |
| s5-14 vote | -29.5% (-3.00, 632) | -9.9% (-2.47, 597) | +2.1% (-0.31, 611) | -12.4% (-1.93, 613) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +2.8% | -12.8% | +0.6% | -3.1% | 0/3 | no | no |
| s0-4 vote | +13.9% | +4.1% | +30.1% | +16.0% | 3/3 | yes | yes |
| s5-9 mean_q | +20.1% | -5.3% | +20.2% | +11.7% | 2/3 | yes | yes |
| s5-9 vote | +9.4% | +2.6% | +7.6% | +6.5% | 1/3 | no | no |
| s10-14 mean_q | -3.5% | +6.5% | +37.9% | +13.6% | 1/3 | no | no |
| s10-14 vote | +0.8% | +8.7% | +0.1% | +3.2% | 0/3 | no | no |
| s5-14 mean_q | -13.5% | +0.9% | -1.0% | -4.6% | 0/3 | no | no |
| s5-14 vote | -10.7% | +0.9% | +5.0% | -1.6% | 1/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 13.0 pp | 19.4 pp | 32.4 pp | 21.6 pp | 25.0 pp | 19.2 pp | 4.3 pp |
| mean_q | fold 2 | 1.4 pp | 4.6 pp | 3.2 pp | 3.1 pp | 2.7 pp | 18.3 pp | 8.9 pp |
| mean_q | fold 3 | 21.2 pp | 37.2 pp | 16.1 pp | 24.8 pp | 0.9 pp | 10.5 pp | 1.5 pp |
| mean_q | mean over folds | 10.9 pp | 4.4 pp | 6.5 pp | 7.3 pp | 9.5 pp | 12.7 pp | 3.9 pp |
| vote | fold 1 | 8.7 pp | 26.2 pp | 17.4 pp | 17.4 pp | 33.3 pp | 19.2 pp | 4.3 pp |
| vote | fold 2 | 10.3 pp | 19.2 pp | 8.9 pp | 12.8 pp | 19.5 pp | 18.3 pp | 8.9 pp |
| vote | fold 3 | 21.0 pp | 30.1 pp | 9.1 pp | 20.1 pp | 24.4 pp | 10.5 pp | 1.5 pp |
| vote | mean over folds | 13.3 pp | 25.1 pp | 11.8 pp | 16.8 pp | 25.7 pp | 12.7 pp | 3.9 pp |

## dqn_dueling_gamma0999_wd1e-4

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

## dqn_dueling_gamma0999_drop02

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -2.3% ± 9.7 | -19.6% | +11.2% | -1.4% (n=5) | -4.5% (n=5) | -1.0% (n=5) | 11.4 pp | +0.43 ± 1.82 | 68 |
| fold 2 | 15 | +4.3% ± 15.0 | -15.5% | +34.5% | +0.3% (n=5) | +14.5% (n=5) | -1.9% (n=5) | 17.3 pp | -0.99 ± 1.77 | 94 |
| fold 3 | 15 | +4.9% ± 6.1 | -5.6% | +17.5% | +2.5% (n=5) | +8.3% (n=5) | +3.9% (n=5) | 7.1 pp | +0.26 ± 0.94 | 62 |
| mean over folds | 15 | +2.3% ± 4.6 | -4.0% | +11.9% | +0.5% (n=5) | +6.1% (n=5) | +0.3% (n=5) | 5.4 pp | -0.10 ± 0.62 | 74 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | +19.0% (+2.49, 415) | -14.1% (-2.45, 103) | +6.6% (+0.36, 126) | +3.9% (+0.14, 215) |
| s0-4 vote | +20.8% (+2.61, 429) | -15.1% (-2.58, 131) | +6.2% (+0.40, 347) | +4.0% (+0.14, 302) |
| s5-9 mean_q | +10.0% (+1.16, 155) | +24.4% (+1.59, 57) | +28.1% (+3.24, 39) | +20.8% (+2.00, 84) |
| s5-9 vote | +12.2% (+1.28, 159) | +22.8% (+1.49, 11) | +18.3% (+2.68, 151) | +17.8% (+1.82, 107) |
| s10-14 mean_q | +4.0% (+0.80, 25) | -4.0% (-4.03, 269) | +11.0% (+1.04, 19) | +3.7% (-0.73, 104) |
| s10-14 vote | +5.5% (+0.88, 19) | -12.4% (-2.25, 134) | +11.0% (+1.04, 19) | +1.3% (-0.11, 57) |
| s5-14 mean_q | -3.9% (+0.33, 51) | +23.6% (+1.48, 122) | +29.2% (+3.36, 27) | +16.3% (+1.72, 67) |
| s5-14 vote | -7.3% (+0.11, 39) | +10.1% (-0.31, 86) | +10.6% (+0.53, 117) | +4.5% (+0.11, 81) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +20.4% | -14.4% | +4.1% | +3.4% | 2/3 | yes | yes |
| s0-4 vote | +22.2% | -15.4% | +3.7% | +3.5% | 2/3 | yes | yes |
| s5-9 mean_q | +14.4% | +9.9% | +19.8% | +14.7% | 3/3 | yes | yes |
| s5-9 vote | +16.7% | +8.3% | +10.0% | +11.7% | 3/3 | yes | yes |
| s10-14 mean_q | +5.1% | -2.1% | +7.1% | +3.4% | 2/3 | yes | yes |
| s10-14 vote | +6.5% | -10.6% | +7.1% | +1.0% | 2/3 | yes | no |
| s5-14 mean_q | -1.1% | +17.3% | +23.1% | +13.1% | 2/3 | yes | yes |
| s5-14 vote | -4.6% | +3.8% | +4.5% | +1.2% | 2/3 | yes | yes |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 9.1 pp | 15.0 pp | 5.9 pp | 10.0 pp | 22.9 pp | 11.4 pp | 3.1 pp |
| mean_q | fold 2 | 38.5 pp | 10.2 pp | 28.4 pp | 25.7 pp | 37.7 pp | 17.3 pp | 14.2 pp |
| mean_q | fold 3 | 21.5 pp | 4.3 pp | 17.2 pp | 14.3 pp | 22.6 pp | 7.1 pp | 5.8 pp |
| mean_q | mean over folds | 17.0 pp | 0.2 pp | 17.1 pp | 11.4 pp | 12.4 pp | 5.4 pp | 5.6 pp |
| vote | fold 1 | 8.7 pp | 15.4 pp | 6.7 pp | 10.3 pp | 28.2 pp | 11.4 pp | 3.1 pp |
| vote | fold 2 | 37.9 pp | 2.7 pp | 35.3 pp | 25.3 pp | 25.2 pp | 17.3 pp | 14.2 pp |
| vote | fold 3 | 12.0 pp | 4.7 pp | 7.3 pp | 8.0 pp | 4.4 pp | 7.1 pp | 5.8 pp |
| vote | mean over folds | 13.8 pp | 2.7 pp | 16.4 pp | 11.0 pp | 0.5 pp | 5.4 pp | 5.6 pp |

## dqn_dueling_gamma0999_steps150k

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -10.4% ± 24.8 | -40.2% | +57.6% | -22.9% (n=5) | +0.0% (n=5) | -8.4% (n=5) | 26.2 pp | -0.26 ± 2.71 | 769 |
| fold 2 | 15 | -0.9% ± 15.8 | -15.3% | +44.1% | +4.2% (n=5) | -2.7% (n=5) | -4.2% (n=5) | 15.9 pp | -1.97 ± 2.37 | 867 |
| fold 3 | 15 | +4.5% ± 12.8 | -11.9% | +33.1% | -0.5% (n=5) | +4.4% (n=5) | +9.8% (n=5) | 14.8 pp | +0.09 ± 1.81 | 711 |
| mean over folds | 15 | -2.3% ± 10.5 | -20.8% | +17.4% | -6.4% (n=5) | +0.6% (n=5) | -1.0% (n=5) | 12.3 pp | -0.72 ± 1.42 | 782 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -16.4% (-0.63, 609) | -23.6% (-5.32, 975) | -4.1% (-0.75, 88) | -14.7% (-2.24, 557) |
| s0-4 vote | -42.4% (-3.36, 610) | -23.7% (-5.53, 1043) | -4.2% (-0.76, 139) | -23.4% (-3.22, 597) |
| s5-9 mean_q | -4.7% (+0.56, 356) | -9.7% (-2.44, 383) | +13.4% (+1.58, 878) | -0.3% (-0.10, 539) |
| s5-9 vote | -9.4% (-0.03, 490) | -19.4% (-3.78, 573) | -2.5% (-1.12, 920) | -10.4% (-1.65, 661) |
| s10-14 mean_q | -3.3% (+0.62, 896) | +8.1% (-0.50, 737) | -25.6% (-4.14, 746) | -6.9% (-1.34, 793) |
| s10-14 vote | -20.4% (-1.24, 1003) | +2.8% (-1.10, 982) | +2.8% (-0.17, 938) | -4.9% (-0.84, 974) |
| s5-14 mean_q | -2.7% (+0.73, 849) | -7.8% (-2.19, 676) | -24.5% (-4.32, 820) | -11.7% (-1.93, 782) |
| s5-14 vote | -27.2% (-2.16, 825) | +4.8% (-0.83, 851) | -25.1% (-4.92, 961) | -15.8% (-2.63, 879) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +6.5% | -27.8% | -3.7% | -8.3% | 0/3 | no | no |
| s0-4 vote | -19.5% | -27.8% | -3.8% | -17.0% | 0/3 | no | no |
| s5-9 mean_q | -4.7% | -7.1% | +9.0% | -0.9% | 1/3 | no | no |
| s5-9 vote | -9.4% | -16.8% | -6.8% | -11.0% | 0/3 | no | no |
| s10-14 mean_q | +5.2% | +12.3% | -35.3% | -6.0% | 1/3 | no | no |
| s10-14 vote | -12.0% | +7.0% | -6.9% | -4.0% | 2/3 | yes | no |
| s5-14 mean_q | +1.5% | -4.4% | -31.6% | -11.5% | 0/3 | no | no |
| s5-14 vote | -23.0% | +8.2% | -32.2% | -15.7% | 1/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 11.7 pp | 13.1 pp | 1.4 pp | 8.8 pp | 13.7 pp | 26.2 pp | 22.9 pp |
| mean_q | fold 2 | 13.9 pp | 31.7 pp | 17.8 pp | 21.1 pp | 15.8 pp | 15.9 pp | 6.9 pp |
| mean_q | fold 3 | 17.5 pp | 21.5 pp | 38.9 pp | 26.0 pp | 20.4 pp | 14.8 pp | 4.8 pp |
| mean_q | mean over folds | 14.4 pp | 7.8 pp | 6.6 pp | 9.6 pp | 3.0 pp | 12.3 pp | 7.0 pp |
| vote | fold 1 | 33.1 pp | 22.1 pp | 11.0 pp | 22.1 pp | 15.2 pp | 26.2 pp | 22.9 pp |
| vote | fold 2 | 4.2 pp | 26.5 pp | 22.3 pp | 17.6 pp | 28.5 pp | 15.9 pp | 6.9 pp |
| vote | fold 3 | 1.8 pp | 7.0 pp | 5.3 pp | 4.7 pp | 20.9 pp | 14.8 pp | 4.8 pp |
| vote | mean over folds | 13.0 pp | 18.5 pp | 5.5 pp | 12.3 pp | 7.6 pp | 12.3 pp | 7.0 pp |
