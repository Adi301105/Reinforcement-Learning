# Reinforcement-Learning
Reinforcement Learning Project Repo

## Setup

Requires Python 3.12 (macOS: `brew install python@3.12`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q   # checks Python version, pinned packages and that TradingEnv runs
```

## Running experiments

One run (one config × one seed) on CPU with one thread, written to `runs/<name>/seed<k>/`
(`config.yaml`, `normalizer.json`, `model.pt` = best checkpoint on val, `model_final.pt`,
`train_log.csv`, `val_history.pkl`, `summary.json`; see the docstring of `src/train.py`):

```bash
python -m src.train --config configs/dqn_baseline.yaml --seed 0          # --overwrite to replace a completed run
```

A sweep runs every config × its `seeds` list (or `--seeds`) as parallel subprocesses
(`OMP_NUM_THREADS=1`, 16 workers by default, see the benchmark below). It is resumable: runs
whose `summary.json` says `ok` or `diverged` are skipped, `failed` or missing runs are rerun,
and a crashed or killed run is marked `status: failed` with the end of its `sweep.log`.
Ctrl-C stops the sweep; rerun the same command to resume.

```bash
python -m src.sweep --configs configs/dqn_baseline.yaml configs/dqn_double.yaml configs/dqn_dueling.yaml \
    --summary-out results/sweep_algo.csv                                  # [--workers 16] [--seeds 0 1] [--timeout S]
python -m src.sweep --configs configs/dqn_*.yaml --report-only            # only aggregate existing runs
```

The report gives, per config, mean ± std over seeds of the best checkpoint and the final
weights: val excess return, val Sharpe, val trades, val share of steps short (-1), train Sharpe
and the train − val Sharpe gap. `--summary-out` writes the per-run rows and these aggregates as CSV.

### Walk-forward validation

W6 in `results/hypotheses.md`: configs are compared over 3 folds (`configs/folds/wf3.yaml`, val
windows 2026-02-17 → 04-17 → 06-17 → 08-17, UTC, end exclusive) × 5 seeds instead of one val
window. Fold k trains on the `data.train_years` calendar years (optional config key, default 1,
used only with `--folds`) right before its val window; folds only set the existing
`data.train_start` / `val_start` / `val_end` keys (`src/folds.py`). Run dirs:
`runs/wf3/fold<k>/<name>/seed<s>/`, next to the derived `runs/wf3/fold<k>/<name>/config_fold.yaml`;
each `summary.json` also has `fold`, `fold_set`, `train_start`, `val_start`, `val_end`.

```bash
python -m src.folds --folds configs/folds/wf3.yaml --train-years 1 2   # once: download + cache every fold's data
python -m src.sweep --configs configs/dqn_dueling.yaml configs/dqn_dueling_selsharpe.yaml \
    configs/dqn_dueling_train2y_wf.yaml --folds configs/folds/wf3.yaml  # resumable, same flags as above
python -m src.ensemble_eval --root runs/wf3            # 5-seed mean-Q ensemble of the final weights, val only
python -m src.walkforward_report --root runs/wf3 --out results/walkforward_wf3.md --csv results/walkforward_wf3.csv
```

The report gives per config the final-weight (and best-checkpoint) val excess return and Sharpe
as mean ± std over folds × seeds and per fold, the number of (fold, seed) pairs beating the parent
(`parent` from the summaries, override with `--parent-map child=parent`), trades, share short,
the train − val Sharpe gap, the ensemble per fold and the market return per fold.

**Seed ensembles (W7).** `src.ensemble_eval` takes `--seeds` (members, default 0–4; every one must be
an ok run, otherwise that config is reported as an error instead of silently shrinking the ensemble),
`--mode mean_q|vote` (argmax of the mean Q-values, default; or majority vote of the members' greedy
actions, ties broken by mean Q, then lowest index) and `--weights final|best`. The original variant
(mean-Q of seeds 0–4) still goes to `ensemble_<weights>/`; every other one goes to
`ensemble_<weights>_<mode>_s<seeds>/`, e.g. `ensemble_final_vote_s0-4` or `ensemble_final_mean_q_s5-14`.
`python -m src.ensemble_report --root runs/wf3 --configs dqn_baseline dqn_dueling_gamma0999 --out
results/ensembles_wf3.md --csv results/ensembles_wf3.csv` compares, on final weights per fold and over
folds, single seeds 0–14 with the ensembles of seeds 0–4, 5–9, 10–14 and 5–14 in both modes: each
ensemble's gain over the mean of its own members, the gap between disjoint 5-seed ensembles next to the
gap between two single seeds, and the decision-rule checks (positive in ≥ 2/3 folds, fold mean above
always-flat).

## CPU vs MPS benchmark

`python -m src.bench` (raw numbers in `results/benchmark.csv`; `--quick` runs a smoke test and writes the gitignored `results/benchmark_quick.csv` instead). Medians of 3 timed repeats after warm-up (except parallel scaling, see below); MPS timings end with `torch.mps.synchronize()`.

**Hardware/software:** MacBook Pro, Apple M5 Pro (18 cores: 6 "Super" + 12 "Performance"; 20 GPU cores), 48 GB, macOS 27.2 · Python 3.12.16, torch 2.15.0 (default intra-op threads: 6), gymnasium 1.2.1, gym-trading-env 0.3.5. Full run: 140 s.

**Env** (`make_env(cfg, "train")`, random actions; device independent): ~140,000 steps/s, `reset()` 0.09 ms. The environment is not the bottleneck; the network is.

**Gradient updates/s** (DQN update: online + target forward, Huber, backward, grad-norm clip 10, Adam; obs dim 7, 5 actions). Left: batch already on the device. Right (`h2d`): includes sampling the CPU numpy replay buffer and the host→device copy, as real training does.

| hidden | batch | cpu-1thread | cpu-default (6 thr) | mps | cpu-1thread h2d | mps h2d |
|---|---:|---:|---:|---:|---:|---:|
| 64x64 | 64 | **6,270** | 4,522 | 1,721 | **5,882** | 777 |
| 64x64 | 256 | **5,335** | 4,226 | 1,750 | **4,976** | 780 |
| 64x64 | 1024 | **3,581** | 1,961 | 1,671 | **3,305** | 760 |
| 128x128 | 64 | **5,482** | 4,206 | 1,748 | **5,212** | 781 |
| 128x128 | 256 | **4,074** | 2,903 | 1,709 | **3,868** | 777 |
| 128x128 | 1024 | **2,157** | 1,510 | 1,616 | **2,060** | 744 |
| 256x256 | 64 | **3,899** | 2,481 | 1,669 | **3,762** | 767 |
| 256x256 | 256 | **2,552** | 1,392 | 1,613 | **2,468** | 758 |
| 256x256 | 1024 | 1,138 | 900 | **1,406** | **1,106** | 698 |

**Action selection** (batch-1 forward + argmax + `.item()`, every env step): CPU ~11 µs vs MPS ~261 µs for all three widths (MPS is ~24× slower; the round trip to the GPU dominates).

**End-to-end DQN proxy** (env step + ε-greedy forward + numpy ring buffer + one update with batch 128 every 4 steps, [128, 128]):

| cpu-1thread | cpu-default (6 thr) | mps |
|---:|---:|---:|
| **12,410** env steps/s | 10,803 | 1,645 |

**Parallel scaling** (K spawned processes, `OMP_NUM_THREADS=1` + `torch.set_num_threads(1)`, each running the end-to-end proxy; a single run per K, per-process value = median across the K workers):

| workers K | 1 | 4 | 8 | 12 | 14 | 16 | 18 |
|---|---:|---:|---:|---:|---:|---:|---:|
| aggregate env steps/s | 12,136 | 47,158 | 80,930 | 97,176 | 112,117 | 117,128 | 119,065 |
| per-process env steps/s | 12,136 | 11,896 | 10,263 | 8,257 | 8,133 | 7,481 | 6,818 |
| efficiency vs. K=1 | 1.00 | 0.98 | 0.85 | 0.68 | 0.67 | 0.62 | 0.56 |

**Decision**
- **Default training device: `cpu`** (`train.device: cpu` unchanged). End to end, CPU with one thread is 7.5× faster than MPS: per-step action selection costs ~250 µs more on MPS, and every update pays the host→device copy, which caps MPS at ~750 updates/s whatever the network size.
- **Use `torch.set_num_threads(1)` (and `OMP_NUM_THREADS=1`) in every training process.** One thread beats the default 6 threads on every update and end-to-end benchmark (the default is ~13% slower end to end and up to ~1.8× slower on updates), even for a single run; batch-1 action selection is a tie within noise (~10–11 µs both).
- **MPS only wins** for on-device updates with large networks and large batches ([256, 256] at batch 1024: 1,406 vs 1,138 updates/s; [128, 128] at batch 1024 only against multi-threaded CPU). Once the replay-buffer copy is included it loses there too, so it is not worth using for these MLPs.
- **Sweep workers: 16.** Aggregate throughput keeps rising up to 16 (117k steps/s, +4.5% over 14) and gains only another +1.7% at 18, which would leave no core free. Per-process speed drops from K=8 on because the extra workers run on the 12 lower-tier "Performance" cores (only 6 are "Super" cores) and share memory bandwidth, so a single run is ~1.6× slower at K=16 than alone. Use 14 if the machine is needed for other work while the sweep runs.
