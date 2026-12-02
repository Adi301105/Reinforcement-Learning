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

## dqn_dueling_gamma0999_clip5

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -2.8% ± 20.1 | -38.6% | +30.0% | -4.0% (n=5) | +1.0% (n=5) | -5.4% (n=5) | 23.7 pp | +0.40 ± 2.18 | 740 |
| fold 2 | 15 | -2.0% ± 18.0 | -33.2% | +28.7% | -0.8% (n=5) | +5.4% (n=5) | -10.5% (n=5) | 21.1 pp | -1.87 ± 2.39 | 719 |
| fold 3 | 15 | -3.3% ± 15.2 | -33.4% | +19.7% | +6.6% (n=5) | -8.7% (n=5) | -7.7% (n=5) | 17.8 pp | -1.09 ± 2.19 | 667 |
| mean over folds | 15 | -2.7% ± 11.4 | -19.7% | +16.1% | +0.6% (n=5) | -0.7% (n=5) | -7.9% (n=5) | 13.3 pp | -0.85 ± 1.38 | 709 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | +15.6% (+2.31, 698) | +29.0% (+1.96, 903) | +5.2% (+0.13, 217) | +16.6% (+1.47, 606) |
| s0-4 vote | +16.4% (+2.34, 825) | +8.3% (-0.49, 957) | +3.3% (-0.13, 359) | +9.3% (+0.57, 714) |
| s5-9 mean_q | -1.8% (+0.76, 403) | +2.6% (-1.20, 421) | +6.1% (+0.25, 864) | +2.3% (-0.06, 563) |
| s5-9 vote | +19.0% (+2.56, 521) | -0.3% (-1.54, 596) | -3.0% (-0.98, 961) | +5.2% (+0.01, 693) |
| s10-14 mean_q | +54.1% (+4.05, 743) | -10.4% (-2.41, 629) | -8.8% (-1.98, 268) | +11.6% (-0.11, 547) |
| s10-14 vote | +59.2% (+4.20, 730) | -28.0% (-4.88, 818) | -12.7% (-2.68, 333) | +6.2% (-1.12, 627) |
| s5-14 mean_q | +16.3% (+2.15, 421) | -10.1% (-2.46, 556) | +11.7% (+0.95, 673) | +6.0% (+0.22, 550) |
| s5-14 vote | +81.0% (+5.73, 450) | -20.7% (-3.95, 700) | +3.2% (-0.15, 467) | +21.1% (+0.54, 539) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +19.6% | +29.8% | -1.4% | +16.0% | 3/3 | yes | yes |
| s0-4 vote | +20.3% | +9.1% | -3.3% | +8.7% | 3/3 | yes | yes |
| s5-9 mean_q | -2.8% | -2.8% | +14.7% | +3.0% | 2/3 | yes | no |
| s5-9 vote | +18.0% | -5.7% | +5.7% | +6.0% | 1/3 | no | yes |
| s10-14 mean_q | +59.5% | +0.1% | -1.1% | +19.5% | 1/3 | no | yes |
| s10-14 vote | +64.6% | -17.5% | -5.0% | +14.0% | 1/3 | no | yes |
| s5-14 mean_q | +18.4% | -7.5% | +19.9% | +10.3% | 2/3 | yes | yes |
| s5-14 vote | +83.2% | -18.2% | +11.3% | +25.5% | 2/3 | yes | yes |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 17.4 pp | 38.4 pp | 55.8 pp | 37.2 pp | 0.6 pp | 23.7 pp | 5.0 pp |
| mean_q | fold 2 | 26.4 pp | 39.4 pp | 13.0 pp | 26.3 pp | 39.1 pp | 21.1 pp | 6.2 pp |
| mean_q | fold 3 | 0.9 pp | 14.0 pp | 14.9 pp | 9.9 pp | 6.5 pp | 17.8 pp | 15.2 pp |
| mean_q | mean over folds | 14.3 pp | 5.0 pp | 9.3 pp | 9.5 pp | 10.7 pp | 13.3 pp | 1.3 pp |
| vote | fold 1 | 2.7 pp | 42.9 pp | 40.2 pp | 28.6 pp | 64.7 pp | 23.7 pp | 5.0 pp |
| vote | fold 2 | 8.6 pp | 36.4 pp | 27.7 pp | 24.2 pp | 29.1 pp | 21.1 pp | 6.2 pp |
| vote | fold 3 | 6.3 pp | 16.0 pp | 9.7 pp | 10.6 pp | 0.1 pp | 17.8 pp | 15.2 pp |
| vote | mean over folds | 4.1 pp | 3.1 pp | 0.9 pp | 2.7 pp | 11.8 pp | 13.3 pp | 1.3 pp |

## dqn_dueling_gamma0999_clip5_rv

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -14.3% ± 18.0 | -50.3% | +11.0% | -21.9% (n=5) | -15.6% (n=5) | -5.3% (n=5) | 20.6 pp | -0.66 ± 1.99 | 867 |
| fold 2 | 15 | -3.7% ± 12.2 | -26.5% | +25.8% | -4.3% (n=5) | -3.3% (n=5) | -3.6% (n=5) | 13.1 pp | -2.32 ± 1.83 | 813 |
| fold 3 | 15 | -8.6% ± 16.1 | -31.4% | +26.2% | -16.6% (n=5) | -1.5% (n=5) | -7.8% (n=5) | 18.5 pp | -1.99 ± 2.26 | 837 |
| mean over folds | 15 | -8.9% ± 10.6 | -32.4% | +8.3% | -14.3% (n=5) | -6.8% (n=5) | -5.6% (n=5) | 11.7 pp | -1.66 ± 1.33 | 839 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -36.6% (-2.83, 770) | -2.7% (-1.90, 639) | -4.3% (-0.94, 581) | -14.5% (-1.89, 663) |
| s0-4 vote | -25.6% (-1.58, 790) | -7.4% (-2.74, 658) | -5.6% (-1.06, 691) | -12.9% (-1.80, 713) |
| s5-9 mean_q | -31.1% (-2.29, 790) | -0.6% (-1.67, 876) | -5.6% (-1.29, 755) | -12.4% (-1.75, 807) |
| s5-9 vote | -25.5% (-1.68, 842) | -1.0% (-1.79, 968) | -12.3% (-2.11, 860) | -13.0% (-1.86, 890) |
| s10-14 mean_q | +5.5% (+1.05, 603) | +11.1% (-0.14, 665) | -18.2% (-3.41, 745) | -0.6% (-0.83, 671) |
| s10-14 vote | +13.7% (+1.71, 676) | +5.1% (-0.78, 743) | -27.4% (-4.65, 832) | -2.8% (-1.24, 750) |
| s5-14 mean_q | -2.4% (+0.52, 602) | -5.6% (-2.06, 785) | -8.4% (-1.72, 671) | -5.4% (-1.09, 686) |
| s5-14 vote | +6.4% (+1.17, 640) | +8.3% (-0.44, 872) | -15.8% (-2.60, 770) | -0.4% (-0.62, 761) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -14.7% | +1.6% | +12.3% | -0.3% | 0/3 | no | no |
| s0-4 vote | -3.8% | -3.1% | +11.0% | +1.4% | 0/3 | no | no |
| s5-9 mean_q | -15.5% | +2.6% | -4.0% | -5.6% | 0/3 | no | no |
| s5-9 vote | -9.9% | +2.2% | -10.8% | -6.2% | 0/3 | no | no |
| s10-14 mean_q | +10.8% | +14.7% | -10.4% | +5.0% | 2/3 | yes | no |
| s10-14 vote | +19.0% | +8.7% | -19.6% | +2.7% | 2/3 | yes | no |
| s5-14 mean_q | +8.1% | -2.2% | -3.7% | +0.7% | 0/3 | no | no |
| s5-14 vote | +16.8% | +11.8% | -11.1% | +5.8% | 2/3 | yes | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 5.5 pp | 42.1 pp | 36.6 pp | 28.1 pp | 34.2 pp | 20.6 pp | 6.3 pp |
| mean_q | fold 2 | 2.1 pp | 13.7 pp | 11.7 pp | 9.2 pp | 2.9 pp | 13.1 pp | 1.1 pp |
| mean_q | fold 3 | 1.2 pp | 13.9 pp | 12.7 pp | 9.3 pp | 4.0 pp | 18.5 pp | 15.1 pp |
| mean_q | mean over folds | 2.1 pp | 14.0 pp | 11.9 pp | 9.3 pp | 9.1 pp | 11.7 pp | 7.5 pp |
| vote | fold 1 | 0.1 pp | 39.4 pp | 39.3 pp | 26.2 pp | 32.0 pp | 20.6 pp | 6.3 pp |
| vote | fold 2 | 6.4 pp | 12.5 pp | 6.2 pp | 8.3 pp | 15.7 pp | 13.1 pp | 1.1 pp |
| vote | fold 3 | 6.7 pp | 21.8 pp | 15.1 pp | 14.5 pp | 10.2 pp | 18.5 pp | 15.1 pp |
| vote | mean over folds | 0.1 pp | 10.0 pp | 10.1 pp | 6.7 pp | 12.5 pp | 11.7 pp | 7.5 pp |

## dqn_dueling_gamma0999_clip5_tech

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -27.0% ± 9.7 | -52.9% | -10.4% | -30.7% (n=5) | -23.9% (n=5) | -26.5% (n=5) | 10.4 pp | -2.09 ± 1.58 | 829 |
| fold 2 | 15 | -6.4% ± 11.4 | -29.7% | +14.9% | -6.9% (n=5) | -11.2% (n=5) | -1.2% (n=5) | 13.0 pp | -2.95 ± 1.92 | 864 |
| fold 3 | 15 | -1.8% ± 12.7 | -23.5% | +21.4% | -1.3% (n=5) | +4.0% (n=5) | -8.1% (n=5) | 14.4 pp | -0.89 ± 1.69 | 813 |
| mean over folds | 15 | -11.8% ± 6.1 | -21.1% | -3.4% | -13.0% (n=5) | -10.4% (n=5) | -12.0% (n=5) | 7.2 pp | -1.98 ± 1.00 | 835 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -15.9% (-0.58, 565) | -2.9% (-2.19, 837) | -4.5% (-0.92, 682) | -7.8% (-1.23, 695) |
| s0-4 vote | -2.3% (+0.56, 676) | -15.5% (-4.29, 880) | +2.7% (-0.16, 781) | -5.0% (-1.29, 779) |
| s5-9 mean_q | -10.4% (-0.11, 687) | -28.6% (-5.65, 734) | -0.9% (-0.50, 441) | -13.3% (-2.09, 621) |
| s5-9 vote | -11.1% (-0.18, 766) | -10.2% (-2.95, 788) | +4.2% (-0.01, 583) | -5.7% (-1.04, 712) |
| s10-14 mean_q | -2.1% (+0.51, 506) | -18.7% (-3.90, 601) | +3.9% (-0.04, 464) | -5.6% (-1.14, 524) |
| s10-14 vote | -0.3% (+0.69, 637) | -6.5% (-2.28, 700) | +0.2% (-0.42, 640) | -2.2% (-0.67, 659) |
| s5-14 mean_q | -22.2% (-1.07, 469) | -12.3% (-2.85, 563) | -7.3% (-1.10, 281) | -13.9% (-1.67, 438) |
| s5-14 vote | -35.4% (-2.43, 584) | +1.1% (-1.24, 642) | +14.1% (+0.87, 434) | -6.7% (-0.93, 553) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +14.7% | +4.0% | -3.2% | +5.1% | 0/3 | no | no |
| s0-4 vote | +28.3% | -8.6% | +4.0% | +7.9% | 1/3 | no | no |
| s5-9 mean_q | +13.5% | -17.4% | -4.9% | -2.9% | 0/3 | no | no |
| s5-9 vote | +12.9% | +1.0% | +0.2% | +4.7% | 1/3 | no | no |
| s10-14 mean_q | +24.4% | -17.4% | +12.0% | +6.3% | 1/3 | no | no |
| s10-14 vote | +26.2% | -5.2% | +8.3% | +9.8% | 1/3 | no | no |
| s5-14 mean_q | +3.0% | -6.0% | -5.2% | -2.7% | 0/3 | no | no |
| s5-14 vote | -10.1% | +7.3% | +16.1% | +4.4% | 2/3 | yes | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 5.5 pp | 13.8 pp | 8.3 pp | 9.2 pp | 6.3 pp | 10.4 pp | 6.7 pp |
| mean_q | fold 2 | 25.7 pp | 15.7 pp | 9.9 pp | 17.1 pp | 9.3 pp | 13.0 pp | 4.3 pp |
| mean_q | fold 3 | 3.6 pp | 8.4 pp | 4.8 pp | 5.6 pp | 2.7 pp | 14.4 pp | 5.3 pp |
| mean_q | mean over folds | 5.5 pp | 2.2 pp | 7.7 pp | 5.1 pp | 6.1 pp | 7.2 pp | 2.6 pp |
| vote | fold 1 | 8.7 pp | 2.0 pp | 10.8 pp | 7.2 pp | 33.0 pp | 10.4 pp | 6.7 pp |
| vote | fold 2 | 5.3 pp | 9.0 pp | 3.7 pp | 6.0 pp | 16.6 pp | 13.0 pp | 4.3 pp |
| vote | fold 3 | 1.5 pp | 2.5 pp | 4.0 pp | 2.7 pp | 11.3 pp | 14.4 pp | 5.3 pp |
| vote | mean over folds | 0.6 pp | 2.8 pp | 3.5 pp | 2.3 pp | 1.7 pp | 7.2 pp | 2.6 pp |

## dqn_dueling_gamma0999_clip5_time

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -1.8% ± 32.3 | -46.2% | +69.6% | +4.9% (n=5) | +14.1% (n=5) | -24.4% (n=5) | 37.4 pp | +0.37 ± 3.05 | 809 |
| fold 2 | 15 | -8.1% ± 12.7 | -25.2% | +13.5% | -13.2% (n=5) | -4.4% (n=5) | -6.6% (n=5) | 15.0 pp | -2.78 ± 1.79 | 786 |
| fold 3 | 15 | +6.1% ± 14.1 | -10.9% | +36.6% | +1.8% (n=5) | +2.6% (n=5) | +14.0% (n=5) | 16.3 pp | +0.17 ± 1.81 | 765 |
| mean over folds | 15 | -1.3% ± 10.1 | -16.2% | +19.9% | -2.2% (n=5) | +4.1% (n=5) | -5.7% (n=5) | 11.7 pp | -0.75 ± 0.98 | 787 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | +4.6% (+1.35, 742) | -5.5% (-2.11, 632) | +1.4% (-0.39, 703) | +0.2% (-0.38, 692) |
| s0-4 vote | -13.5% (-0.45, 710) | -19.8% (-3.97, 655) | +19.9% (+1.76, 765) | -4.5% (-0.89, 710) |
| s5-9 mean_q | +15.9% (+2.34, 681) | +4.8% (-0.80, 725) | +20.6% (+2.00, 717) | +13.7% (+1.18, 708) |
| s5-9 vote | -6.2% (+0.29, 722) | +3.8% (-0.88, 702) | +5.4% (+0.14, 716) | +1.0% (-0.15, 713) |
| s10-14 mean_q | -20.5% (-1.16, 701) | -17.2% (-4.09, 675) | +19.0% (+1.93, 536) | -6.2% (-1.11, 637) |
| s10-14 vote | +14.5% (+1.96, 690) | -16.3% (-3.72, 655) | +28.3% (+3.00, 581) | +8.8% (+0.42, 642) |
| s5-14 mean_q | -30.0% (-2.38, 645) | -21.9% (-4.44, 634) | +13.4% (+1.22, 528) | -12.9% (-1.87, 602) |
| s5-14 vote | -16.9% (-0.78, 608) | -21.8% (-4.22, 570) | +10.1% (+0.74, 494) | -9.5% (-1.42, 557) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -0.3% | +7.8% | -0.4% | +2.4% | 2/3 | yes | no |
| s0-4 vote | -18.5% | -6.6% | +18.1% | -2.3% | 1/3 | no | no |
| s5-9 mean_q | +1.8% | +9.1% | +18.0% | +9.6% | 3/3 | yes | yes |
| s5-9 vote | -20.2% | +8.2% | +2.8% | -3.1% | 2/3 | yes | no |
| s10-14 mean_q | +3.9% | -10.5% | +5.0% | -0.5% | 1/3 | no | no |
| s10-14 vote | +38.9% | -9.7% | +14.3% | +14.5% | 2/3 | yes | yes |
| s5-14 mean_q | -24.8% | -16.4% | +5.1% | -12.1% | 1/3 | no | no |
| s5-14 vote | -11.8% | -16.2% | +1.8% | -8.7% | 1/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 11.2 pp | 25.2 pp | 36.4 pp | 24.3 pp | 34.7 pp | 37.4 pp | 9.1 pp |
| mean_q | fold 2 | 10.3 pp | 11.7 pp | 21.9 pp | 14.6 pp | 16.5 pp | 15.0 pp | 8.9 pp |
| mean_q | fold 3 | 19.2 pp | 17.6 pp | 1.6 pp | 12.8 pp | 12.0 pp | 16.3 pp | 0.8 pp |
| mean_q | mean over folds | 13.6 pp | 6.4 pp | 20.0 pp | 13.3 pp | 13.0 pp | 11.7 pp | 6.3 pp |
| vote | fold 1 | 7.4 pp | 28.0 pp | 20.6 pp | 18.7 pp | 3.4 pp | 37.4 pp | 9.1 pp |
| vote | fold 2 | 23.6 pp | 3.5 pp | 20.1 pp | 15.7 pp | 2.0 pp | 15.0 pp | 8.9 pp |
| vote | fold 3 | 14.5 pp | 8.5 pp | 23.0 pp | 15.3 pp | 9.8 pp | 16.3 pp | 0.8 pp |
| vote | mean over folds | 5.5 pp | 13.3 pp | 7.8 pp | 8.9 pp | 5.0 pp | 11.7 pp | 6.3 pp |

## dqn_dueling_gamma0999_clip5_drop02

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -8.3% ± 14.4 | -41.3% | +9.9% | -15.7% (n=5) | -1.3% (n=5) | -7.8% (n=5) | 16.5 pp | -0.29 ± 1.53 | 71 |
| fold 2 | 15 | +7.4% ± 12.9 | -15.7% | +24.8% | +11.2% (n=5) | +10.8% (n=5) | +0.3% (n=5) | 15.0 pp | -0.50 ± 1.52 | 121 |
| fold 3 | 15 | +3.5% ± 5.5 | -3.7% | +13.9% | +6.2% (n=5) | +2.6% (n=5) | +1.8% (n=5) | 6.4 pp | -0.04 ± 0.88 | 66 |
| mean over folds | 15 | +0.9% ± 8.0 | -16.5% | +14.3% | +0.6% (n=5) | +4.0% (n=5) | -1.9% (n=5) | 9.0 pp | -0.28 ± 0.93 | 86 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -27.1% (-2.15, 231) | +27.4% (+1.76, 189) | +2.9% (-0.20, 115) | +1.1% (-0.20, 178) |
| s0-4 vote | -31.8% (-2.77, 276) | +33.4% (+2.39, 191) | +19.1% (+2.06, 106) | +6.9% (+0.56, 191) |
| s5-9 mean_q | -15.7% (-1.21, 344) | +33.6% (+2.67, 99) | +11.7% (+1.13, 17) | +9.9% (+0.86, 153) |
| s5-9 vote | -4.4% (+0.30, 55) | +41.2% (+3.36, 179) | +9.2% (+0.76, 31) | +15.3% (+1.47, 88) |
| s10-14 mean_q | -24.5% (-2.01, 56) | -9.2% (-1.95, 140) | -6.4% (-1.56, 65) | -13.4% (-1.84, 87) |
| s10-14 vote | -25.2% (-2.11, 58) | -7.8% (-1.79, 130) | -0.8% (-0.83, 47) | -11.3% (-1.58, 78) |
| s5-14 mean_q | -28.4% (-2.57, 89) | -5.7% (-2.30, 799) | -5.7% (-1.43, 41) | -13.3% (-2.10, 310) |
| s5-14 vote | -18.6% (-0.65, 71) | -16.5% (-3.78, 790) | +10.2% (+0.90, 33) | -8.3% (-1.18, 298) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -11.4% | +16.2% | -3.3% | +0.5% | 2/3 | yes | no |
| s0-4 vote | -16.1% | +22.1% | +12.9% | +6.3% | 2/3 | yes | yes |
| s5-9 mean_q | -14.4% | +22.8% | +9.1% | +5.8% | 2/3 | yes | yes |
| s5-9 vote | -3.2% | +30.4% | +6.6% | +11.3% | 2/3 | yes | yes |
| s10-14 mean_q | -16.6% | -9.5% | -8.2% | -11.4% | 0/3 | no | no |
| s10-14 vote | -17.3% | -8.1% | -2.6% | -9.3% | 0/3 | no | no |
| s5-14 mean_q | -23.9% | -11.2% | -7.9% | -14.3% | 0/3 | no | no |
| s5-14 vote | -14.1% | -22.0% | +8.0% | -9.4% | 1/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 11.4 pp | 2.6 pp | 8.8 pp | 7.6 pp | 1.3 pp | 16.5 pp | 14.5 pp |
| mean_q | fold 2 | 6.2 pp | 36.6 pp | 42.8 pp | 28.6 pp | 33.1 pp | 15.0 pp | 0.4 pp |
| mean_q | fold 3 | 8.8 pp | 9.3 pp | 18.1 pp | 12.1 pp | 8.6 pp | 6.4 pp | 3.6 pp |
| mean_q | mean over folds | 8.8 pp | 14.4 pp | 23.2 pp | 15.5 pp | 14.3 pp | 9.0 pp | 3.5 pp |
| vote | fold 1 | 27.4 pp | 6.6 pp | 20.7 pp | 18.2 pp | 13.2 pp | 16.5 pp | 14.5 pp |
| vote | fold 2 | 7.9 pp | 41.2 pp | 49.0 pp | 32.7 pp | 49.8 pp | 15.0 pp | 0.4 pp |
| vote | fold 3 | 9.9 pp | 20.0 pp | 10.0 pp | 13.3 pp | 9.0 pp | 6.4 pp | 3.6 pp |
| vote | mean over folds | 8.4 pp | 18.2 pp | 26.6 pp | 17.7 pp | 15.2 pp | 9.0 pp | 3.5 pp |

## dqn_dueling_gamma0999_clip5_drop02_rv

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -1.4% ± 18.2 | -24.7% | +37.6% | -5.6% (n=5) | +2.4% (n=5) | -1.1% (n=5) | 20.7 pp | +0.50 ± 1.65 | 162 |
| fold 2 | 15 | +3.2% ± 16.0 | -17.9% | +31.4% | -0.6% (n=5) | +13.0% (n=5) | -2.7% (n=5) | 18.5 pp | -0.97 ± 2.06 | 122 |
| fold 3 | 15 | +4.1% ± 16.6 | -18.6% | +42.2% | +7.3% (n=5) | +3.0% (n=5) | +1.8% (n=5) | 19.1 pp | +0.14 ± 2.05 | 86 |
| mean over folds | 15 | +2.0% ± 10.6 | -13.0% | +17.9% | +0.4% (n=5) | +6.1% (n=5) | -0.7% (n=5) | 12.5 pp | -0.11 ± 1.19 | 123 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -20.4% (-0.82, 289) | -16.0% (-2.82, 198) | +18.9% (+1.91, 190) | -5.8% (-0.58, 226) |
| s0-4 vote | -5.8% (+0.21, 69) | -5.6% (-1.61, 151) | +19.5% (+1.95, 194) | +2.7% (+0.19, 138) |
| s5-9 mean_q | +38.9% (+3.61, 410) | -10.3% (-3.03, 135) | -7.4% (-1.61, 377) | +7.1% (-0.34, 307) |
| s5-9 vote | +14.2% (+1.94, 413) | -2.2% (-1.97, 94) | +1.3% (-0.26, 33) | +4.4% (-0.09, 180) |
| s10-14 mean_q | +2.2% (+1.03, 223) | -21.3% (-3.33, 176) | +12.6% (+1.05, 207) | -2.2% (-0.42, 202) |
| s10-14 vote | -0.4% (+0.82, 227) | -24.2% (-3.68, 144) | +1.9% (-0.30, 221) | -7.5% (-1.05, 197) |
| s5-14 mean_q | +9.3% (+1.55, 343) | +1.8% (-1.22, 233) | +8.8% (+0.56, 283) | +6.6% (+0.30, 286) |
| s5-14 vote | +9.4% (+1.58, 377) | +5.3% (-0.84, 199) | -15.9% (-1.92, 99) | -0.4% (-0.39, 225) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -14.8% | -15.4% | +11.5% | -6.3% | 1/3 | no | no |
| s0-4 vote | -0.3% | -5.1% | +12.2% | +2.3% | 1/3 | no | yes |
| s5-9 mean_q | +36.5% | -23.3% | -10.5% | +0.9% | 1/3 | no | yes |
| s5-9 vote | +11.8% | -15.2% | -1.8% | -1.7% | 2/3 | yes | yes |
| s10-14 mean_q | +3.2% | -18.6% | +10.8% | -1.5% | 2/3 | yes | no |
| s10-14 vote | +0.7% | -21.4% | +0.1% | -6.9% | 1/3 | no | no |
| s5-14 mean_q | +8.6% | -3.3% | +6.4% | +3.9% | 3/3 | yes | yes |
| s5-14 vote | +8.7% | +0.2% | -18.3% | -3.1% | 2/3 | yes | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 59.3 pp | 22.6 pp | 36.8 pp | 39.5 pp | 29.7 pp | 20.7 pp | 8.0 pp |
| mean_q | fold 2 | 5.7 pp | 5.3 pp | 11.0 pp | 7.3 pp | 17.8 pp | 18.5 pp | 13.5 pp |
| mean_q | fold 3 | 26.3 pp | 6.3 pp | 20.0 pp | 17.5 pp | 10.1 pp | 19.1 pp | 4.3 pp |
| mean_q | mean over folds | 12.9 pp | 3.7 pp | 9.2 pp | 8.6 pp | 12.5 pp | 12.5 pp | 5.7 pp |
| vote | fold 1 | 20.0 pp | 5.5 pp | 14.6 pp | 13.4 pp | 15.3 pp | 20.7 pp | 8.0 pp |
| vote | fold 2 | 3.4 pp | 18.6 pp | 22.0 pp | 14.6 pp | 10.9 pp | 18.5 pp | 13.5 pp |
| vote | fold 3 | 18.3 pp | 17.6 pp | 0.7 pp | 12.2 pp | 35.5 pp | 19.1 pp | 4.3 pp |
| vote | mean over folds | 1.7 pp | 10.2 pp | 12.0 pp | 8.0 pp | 3.1 pp | 12.5 pp | 5.7 pp |

## dqn_dueling_gamma0999_clip5_drop02_tech

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -2.1% ± 11.8 | -28.6% | +13.6% | +9.4% (n=5) | -14.5% (n=5) | -1.1% (n=5) | 13.4 pp | +1.24 ± 2.03 | 133 |
| fold 2 | 15 | +13.1% ± 18.1 | -12.8% | +50.5% | +8.4% (n=5) | +16.0% (n=5) | +15.1% (n=5) | 20.7 pp | +0.06 ± 2.07 | 121 |
| fold 3 | 15 | +11.8% ± 12.3 | -7.6% | +35.7% | +18.1% (n=5) | +9.6% (n=5) | +7.7% (n=5) | 14.4 pp | +1.28 ± 1.58 | 56 |
| mean over folds | 15 | +7.6% ± 6.9 | -3.7% | +21.4% | +11.9% (n=5) | +3.7% (n=5) | +7.2% (n=5) | 8.0 pp | +0.86 ± 0.79 | 103 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -15.2% (-0.45, 275) | -16.2% (-2.84, 241) | +42.1% (+4.61, 61) | +3.6% (+0.44, 192) |
| s0-4 vote | +26.8% (+2.79, 459) | -12.3% (-2.36, 168) | +33.6% (+3.86, 33) | +16.0% (+1.43, 220) |
| s5-9 mean_q | -26.9% (-2.31, 181) | +39.5% (+3.07, 109) | +7.5% (+0.41, 97) | +6.7% (+0.39, 129) |
| s5-9 vote | -21.9% (-1.70, 55) | +15.5% (+0.42, 39) | +7.9% (+0.43, 131) | +0.5% (-0.29, 75) |
| s10-14 mean_q | -4.6% (+0.49, 501) | -2.7% (-1.35, 253) | +12.2% (+1.00, 218) | +1.7% (+0.05, 324) |
| s10-14 vote | -1.7% (+0.79, 509) | +28.1% (+1.77, 84) | +5.6% (+0.18, 211) | +10.7% (+0.91, 268) |
| s5-14 mean_q | -10.7% (-0.18, 286) | +52.8% (+4.01, 144) | +18.4% (+1.65, 89) | +20.2% (+1.83, 173) |
| s5-14 vote | -9.1% (+0.00, 125) | +19.8% (+0.93, 41) | +15.3% (+1.25, 141) | +8.7% (+0.72, 102) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -24.6% | -24.6% | +24.0% | -8.4% | 1/3 | no | yes |
| s0-4 vote | +17.4% | -20.7% | +15.5% | +4.1% | 2/3 | yes | yes |
| s5-9 mean_q | -12.3% | +23.5% | -2.1% | +3.0% | 2/3 | yes | yes |
| s5-9 vote | -7.3% | -0.4% | -1.7% | -3.2% | 2/3 | yes | no |
| s10-14 mean_q | -3.4% | -17.8% | +4.5% | -5.6% | 1/3 | no | no |
| s10-14 vote | -0.5% | +13.0% | -2.1% | +3.5% | 2/3 | yes | yes |
| s5-14 mean_q | -2.9% | +37.3% | +9.7% | +14.7% | 2/3 | yes | yes |
| s5-14 vote | -1.3% | +4.3% | +6.6% | +3.2% | 2/3 | yes | yes |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 11.6 pp | 10.6 pp | 22.3 pp | 14.8 pp | 4.5 pp | 13.4 pp | 23.9 pp |
| mean_q | fold 2 | 55.7 pp | 13.6 pp | 42.2 pp | 37.2 pp | 69.1 pp | 20.7 pp | 7.6 pp |
| mean_q | fold 3 | 34.6 pp | 29.9 pp | 4.7 pp | 23.1 pp | 23.8 pp | 14.4 pp | 8.5 pp |
| mean_q | mean over folds | 3.2 pp | 1.9 pp | 5.1 pp | 3.4 pp | 16.6 pp | 8.0 pp | 8.3 pp |
| vote | fold 1 | 48.6 pp | 28.5 pp | 20.2 pp | 32.4 pp | 35.9 pp | 13.4 pp | 23.9 pp |
| vote | fold 2 | 27.9 pp | 40.5 pp | 12.6 pp | 27.0 pp | 32.1 pp | 20.7 pp | 7.6 pp |
| vote | fold 3 | 25.7 pp | 28.0 pp | 2.3 pp | 18.7 pp | 18.4 pp | 14.4 pp | 8.5 pp |
| vote | mean over folds | 15.5 pp | 5.3 pp | 10.2 pp | 10.3 pp | 7.4 pp | 8.0 pp | 8.3 pp |

## dqn_dueling_gamma0999_clip5_drop02_time

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -2.1% ± 10.0 | -18.6% | +18.1% | +1.9% (n=5) | -4.8% (n=5) | -3.4% (n=5) | 11.6 pp | +0.71 ± 0.99 | 208 |
| fold 2 | 15 | +4.4% ± 13.4 | -21.8% | +23.2% | -0.5% (n=5) | +12.7% (n=5) | +1.0% (n=5) | 15.7 pp | -0.90 ± 1.68 | 216 |
| fold 3 | 15 | +6.0% ± 10.6 | -20.7% | +22.1% | +8.9% (n=5) | +4.0% (n=5) | +5.0% (n=5) | 11.8 pp | +0.23 ± 1.50 | 103 |
| mean over folds | 15 | +2.8% ± 4.9 | -4.3% | +11.4% | +3.4% (n=5) | +4.0% (n=5) | +0.9% (n=5) | 5.9 pp | +0.01 ± 0.65 | 175 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -9.1% (+0.00, 336) | -1.6% (-1.35, 370) | +17.8% (+1.63, 173) | +2.4% (+0.10, 293) |
| s0-4 vote | -8.1% (+0.10, 386) | +1.1% (-1.07, 403) | +13.1% (+1.08, 187) | +2.0% (+0.04, 325) |
| s5-9 mean_q | -7.5% (+0.17, 281) | +21.4% (+1.08, 163) | +19.3% (+1.90, 177) | +11.1% (+1.05, 207) |
| s5-9 vote | +10.9% (+1.91, 259) | +25.8% (+1.64, 95) | +31.0% (+3.30, 73) | +22.6% (+2.28, 142) |
| s10-14 mean_q | +10.6% (+1.77, 337) | -16.5% (-2.92, 387) | +5.4% (+0.17, 130) | -0.2% (-0.33, 285) |
| s10-14 vote | -10.8% (-0.20, 173) | -2.3% (-1.30, 283) | +0.8% (-0.50, 136) | -4.1% (-0.66, 197) |
| s5-14 mean_q | +19.2% (+2.51, 341) | +14.2% (+0.20, 213) | -0.0% (-0.61, 148) | +11.1% (+0.70, 234) |
| s5-14 vote | +18.3% (+2.60, 201) | +3.7% (-1.09, 157) | +1.8% (-0.36, 87) | +7.9% (+0.38, 148) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -10.9% | -1.1% | +8.9% | -1.0% | 1/3 | no | no |
| s0-4 vote | -9.9% | +1.6% | +4.2% | -1.4% | 2/3 | yes | no |
| s5-9 mean_q | -2.7% | +8.7% | +15.3% | +7.1% | 2/3 | yes | yes |
| s5-9 vote | +15.7% | +13.1% | +27.0% | +18.6% | 3/3 | yes | yes |
| s10-14 mean_q | +14.0% | -17.6% | +0.4% | -1.1% | 2/3 | yes | no |
| s10-14 vote | -7.4% | -3.4% | -4.2% | -5.0% | 1/3 | no | no |
| s5-14 mean_q | +23.3% | +7.3% | -4.5% | +8.7% | 2/3 | yes | yes |
| s5-14 vote | +22.4% | -3.2% | -2.8% | +5.5% | 3/3 | yes | yes |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 1.6 pp | 19.7 pp | 18.0 pp | 13.1 pp | 28.3 pp | 11.6 pp | 6.6 pp |
| mean_q | fold 2 | 23.0 pp | 14.9 pp | 37.9 pp | 25.3 pp | 15.8 pp | 15.7 pp | 13.3 pp |
| mean_q | fold 3 | 1.5 pp | 12.4 pp | 13.9 pp | 9.2 pp | 17.8 pp | 11.8 pp | 4.9 pp |
| mean_q | mean over folds | 8.7 pp | 2.5 pp | 11.3 pp | 7.5 pp | 8.8 pp | 5.9 pp | 0.6 pp |
| vote | fold 1 | 19.0 pp | 2.8 pp | 21.7 pp | 14.5 pp | 26.3 pp | 11.6 pp | 6.6 pp |
| vote | fold 2 | 24.7 pp | 3.4 pp | 28.1 pp | 18.7 pp | 2.6 pp | 15.7 pp | 13.3 pp |
| vote | fold 3 | 17.9 pp | 12.3 pp | 30.2 pp | 20.1 pp | 11.4 pp | 11.8 pp | 4.9 pp |
| vote | mean over folds | 20.5 pp | 6.2 pp | 26.7 pp | 17.8 pp | 5.9 pp | 5.9 pp | 0.6 pp |
