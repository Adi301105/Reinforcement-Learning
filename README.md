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
