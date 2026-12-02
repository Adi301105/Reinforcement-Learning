# Seed ensembles vs single seeds (wf3)

Final weights, val. Excess = portfolio − buy & hold return; always-flat excess = −market.

## Reference

| | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| market (buy & hold) | +11.3% | -12.4% | -2.5% | -1.2% |
| always-flat excess | -11.3% | +12.4% | +2.5% | +1.2% |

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
| s0-4 mean_q | +3.7% | -8.7% | +4.0% | -0.3% | 1/3 | no | yes |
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

## dqn_dueling_gamma0999_win24

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -20.2% ± 18.4 | -56.0% | +9.2% | -6.6% (n=5) | -22.4% (n=5) | -31.4% (n=5) | 21.6 pp | -1.10 ± 2.46 | 917 |
| fold 2 | 15 | -1.8% ± 26.7 | -35.1% | +60.9% | -13.9% (n=5) | +5.2% (n=5) | +3.4% (n=5) | 29.1 pp | -2.88 ± 3.58 | 941 |
| fold 3 | 15 | -15.2% ± 12.6 | -32.8% | +6.7% | -18.9% (n=5) | -14.2% (n=5) | -12.4% (n=5) | 14.9 pp | -2.97 ± 2.19 | 987 |
| mean over folds | 15 | -12.4% ± 8.5 | -32.9% | +0.8% | -13.2% (n=5) | -10.5% (n=5) | -13.5% (n=5) | 9.5 pp | -2.32 ± 1.24 | 948 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -13.9% (-0.43, 738) | -23.0% (-5.92, 906) | -8.1% (-1.60, 1045) | -15.0% (-2.65, 896) |
| s0-4 vote | -1.2% (+1.56, 786) | -41.1% (-9.61, 979) | -20.6% (-3.72, 1038) | -21.0% (-3.92, 934) |
| s5-9 mean_q | -36.9% (-2.96, 908) | +3.6% (-1.44, 838) | -16.9% (-3.10, 999) | -16.7% (-2.50, 915) |
| s5-9 vote | -28.6% (-1.88, 933) | -1.3% (-2.09, 907) | -23.4% (-3.72, 1031) | -17.8% (-2.56, 957) |
| s10-14 mean_q | -44.3% (-4.33, 808) | -16.2% (-5.26, 1008) | -26.2% (-4.86, 1004) | -28.9% (-4.82, 940) |
| s10-14 vote | -49.4% (-5.10, 818) | -8.0% (-3.49, 999) | -13.5% (-2.49, 1026) | -23.7% (-3.69, 948) |
| s5-14 mean_q | -49.1% (-4.68, 880) | +21.4% (+0.88, 852) | -13.8% (-2.45, 941) | -13.8% (-2.08, 891) |
| s5-14 vote | -43.0% (-3.73, 821) | +10.9% (-0.50, 906) | -12.1% (-2.08, 963) | -14.7% (-2.10, 897) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | -7.3% | -9.0% | +10.8% | -1.8% | 0/3 | no | no |
| s0-4 vote | +5.4% | -27.1% | -1.7% | -7.8% | 0/3 | no | no |
| s5-9 mean_q | -14.5% | -1.6% | -2.7% | -6.3% | 1/3 | no | no |
| s5-9 vote | -6.2% | -6.5% | -9.2% | -7.3% | 0/3 | no | no |
| s10-14 mean_q | -12.8% | -19.5% | -13.8% | -15.4% | 0/3 | no | no |
| s10-14 vote | -18.0% | -11.4% | -1.1% | -10.2% | 0/3 | no | no |
| s5-14 mean_q | -22.2% | +17.1% | -0.5% | -1.9% | 1/3 | no | no |
| s5-14 vote | -16.0% | +6.7% | +1.2% | -2.7% | 1/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 23.0 pp | 30.4 pp | 7.4 pp | 20.3 pp | 35.2 pp | 21.6 pp | 15.8 pp |
| mean_q | fold 2 | 26.6 pp | 6.8 pp | 19.7 pp | 17.7 pp | 44.4 pp | 29.1 pp | 19.1 pp |
| mean_q | fold 3 | 8.8 pp | 18.1 pp | 9.3 pp | 12.1 pp | 5.7 pp | 14.9 pp | 4.7 pp |
| mean_q | mean over folds | 1.7 pp | 13.9 pp | 12.2 pp | 9.3 pp | 1.2 pp | 9.5 pp | 2.7 pp |
| vote | fold 1 | 27.4 pp | 48.2 pp | 20.8 pp | 32.1 pp | 41.7 pp | 21.6 pp | 15.8 pp |
| vote | fold 2 | 39.8 pp | 33.1 pp | 6.7 pp | 26.5 pp | 52.0 pp | 29.1 pp | 19.1 pp |
| vote | fold 3 | 2.8 pp | 7.1 pp | 9.9 pp | 6.6 pp | 8.6 pp | 14.9 pp | 4.7 pp |
| vote | mean over folds | 3.2 pp | 2.7 pp | 5.9 pp | 3.9 pp | 6.3 pp | 9.5 pp | 2.7 pp |

## dqn_dueling_gamma0999_win72

Single-seed runs (seeds 0-14): ok 45.

### Single seeds

| | n | excess mean ± std | min | max | s0-4 | s5-9 | s10-14 | mean pairwise abs diff | Sharpe mean ± std | trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fold 1 | 15 | -18.9% ± 19.7 | -55.9% | +18.3% | -27.8% (n=5) | -8.8% (n=5) | -20.2% (n=5) | 22.4 pp | -0.78 ± 2.14 | 904 |
| fold 2 | 15 | -10.7% ± 16.6 | -36.7% | +25.3% | -4.9% (n=5) | -15.7% (n=5) | -11.6% (n=5) | 19.3 pp | -3.49 ± 2.71 | 946 |
| fold 3 | 15 | -7.6% ± 15.5 | -32.0% | +29.7% | -0.5% (n=5) | -5.7% (n=5) | -16.6% (n=5) | 17.4 pp | -1.61 ± 2.53 | 862 |
| mean over folds | 15 | -12.4% ± 9.7 | -32.7% | -0.6% | -11.1% (n=5) | -10.1% (n=5) | -16.2% (n=5) | 11.3 pp | -1.96 ± 1.36 | 904 |

### Ensembles: val excess (Sharpe, trades)

| ensemble | fold 1 | fold 2 | fold 3 | mean over folds |
|---|---:|---:|---:|---:|
| s0-4 mean_q | -25.9% (-1.15, 609) | -10.7% (-3.85, 907) | +2.5% (+0.24, 919) | -11.4% (-1.59, 812) |
| s0-4 vote | -19.6% (-0.59, 639) | -26.6% (-6.70, 983) | +7.0% (+0.86, 912) | -13.1% (-2.15, 845) |
| s5-9 mean_q | +4.1% (+1.84, 894) | -25.9% (-6.92, 949) | -5.2% (-1.05, 879) | -9.0% (-2.04, 907) |
| s5-9 vote | -2.8% (+0.98, 957) | -33.7% (-8.52, 949) | -7.8% (-1.51, 919) | -14.8% (-3.01, 942) |
| s10-14 mean_q | -17.0% (-0.48, 925) | -28.7% (-6.24, 970) | -17.4% (-4.23, 888) | -21.0% (-3.65, 928) |
| s10-14 vote | -24.3% (-1.16, 903) | -24.9% (-5.25, 987) | -18.9% (-4.26, 957) | -22.7% (-3.56, 949) |
| s5-14 mean_q | +1.6% (+1.35, 885) | -32.3% (-7.61, 962) | -21.3% (-4.96, 825) | -17.3% (-3.74, 891) |
| s5-14 vote | -13.8% (-0.15, 882) | -18.8% (-4.24, 1008) | -19.4% (-4.07, 887) | -17.3% (-2.82, 926) |

### Ensemble gain (ensemble − mean of its own members) and decision-rule checks

| ensemble | gain fold 1 | gain fold 2 | gain fold 3 | gain mean over folds | positive folds | ≥ 2/3 positive | mean above always-flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| s0-4 mean_q | +1.9% | -5.8% | +3.0% | -0.3% | 1/3 | no | no |
| s0-4 vote | +8.2% | -21.7% | +7.5% | -2.0% | 1/3 | no | no |
| s5-9 mean_q | +12.8% | -10.2% | +0.5% | +1.1% | 1/3 | no | no |
| s5-9 vote | +5.9% | -18.0% | -2.1% | -4.7% | 0/3 | no | no |
| s10-14 mean_q | +3.2% | -17.1% | -0.8% | -4.9% | 0/3 | no | no |
| s10-14 vote | -4.1% | -13.3% | -2.3% | -6.6% | 0/3 | no | no |
| s5-14 mean_q | +16.1% | -18.6% | -10.1% | -4.2% | 1/3 | no | no |
| s5-14 vote | +0.7% | -5.1% | -8.3% | -4.2% | 0/3 | no | no |

### Ensemble gaps vs single seeds: |difference| of val excess

Mean-over-folds rows: |difference of fold-mean values| (single seeds: of each seed's fold-mean).

| mode | | \|s0-4 − s5-9\| | \|s0-4 − s10-14\| | \|s5-9 − s10-14\| | mean of the 3 disjoint gaps | 10 vs 5: \|s5-14 − s0-4\| | single seeds: mean pairwise \|diff\| | single seeds: \|mean s0-4 − mean s5-9\| |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mean_q | fold 1 | 30.0 pp | 8.9 pp | 21.1 pp | 20.0 pp | 27.5 pp | 22.4 pp | 19.1 pp |
| mean_q | fold 2 | 15.2 pp | 18.0 pp | 2.8 pp | 12.0 pp | 21.6 pp | 19.3 pp | 10.9 pp |
| mean_q | fold 3 | 7.7 pp | 19.9 pp | 12.2 pp | 13.2 pp | 23.8 pp | 17.4 pp | 5.2 pp |
| mean_q | mean over folds | 2.4 pp | 9.7 pp | 12.0 pp | 8.0 pp | 5.9 pp | 11.3 pp | 1.0 pp |
| vote | fold 1 | 16.8 pp | 4.7 pp | 21.5 pp | 14.3 pp | 5.8 pp | 22.4 pp | 19.1 pp |
| vote | fold 2 | 7.1 pp | 1.6 pp | 8.8 pp | 5.9 pp | 7.8 pp | 19.3 pp | 10.9 pp |
| vote | fold 3 | 14.8 pp | 25.9 pp | 11.1 pp | 17.3 pp | 26.4 pp | 17.4 pp | 5.2 pp |
| vote | mean over folds | 1.7 pp | 9.7 pp | 7.9 pp | 6.4 pp | 4.3 pp | 11.3 pp | 1.0 pp |
