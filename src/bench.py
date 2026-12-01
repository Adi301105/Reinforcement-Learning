"""CPU vs MPS benchmark for the DQN workload (issue #1, Setup).

    python -m src.bench                 # full run (a few minutes), writes results/benchmark.csv
    python -m src.bench --quick         # tiny smoke run

Measures (median of a few timed repeats, after warm-up; MPS timings end with
torch.mps.synchronize(), and .item() forces a sync for action selection):
  1. env_step / env_reset   make_env(cfg, "train") with random actions (device independent)
  2. action_select          batch-1 forward + argmax + .item(), per device config
  3. update / update_h2d    DQN update (online fwd, target fwd under no_grad, max next-Q, TD target,
                            Huber, backward, grad-norm clip 10, Adam) with the batch already on the
                            device / including sampling the numpy replay buffer + host->device copy
  4. e2e                    minimal DQN loop: env step + eps-greedy forward + numpy ring buffer +
                            one update (batch 128) every 4 env steps, hidden [128, 128]
  5. parallel               K spawned CPU processes (OMP_NUM_THREADS=1, set_num_threads(1)) each
                            running the e2e proxy; aggregate and per-process env steps/s

Output: tidy CSV with columns benchmark, device, hidden, batch, workers, metric, value.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import platform
import statistics
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.envs import make_env  # imports gym_trading_env, which sets warnings.filterwarnings("error")
from src.utils import set_seed

COLUMNS = ["benchmark", "device", "hidden", "batch", "workers", "metric", "value"]
DEVICE_CONFIGS = ("cpu-1thread", "cpu-default", "mps")
OBS_DIM, N_ACTIONS = 7, 5
DEFAULT_THREADS = torch.get_num_threads()  # captured at import, before any set_num_threads


def _relax_warnings() -> None:
    """gym_trading_env turns every warning into an error process-wide; undo that for the benchmark
    (otherwise any harmless torch/MPS UserWarning would abort a timing run)."""
    warnings.simplefilter("default")


# --- helpers ---------------------------------------------------------------------------------------

def load_cfg(path="configs/dqn_baseline.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_env_factory(cfg):
    """Default env factory (module level so spawned workers can unpickle it)."""
    return make_env(cfg, "train")


def setup_device(name: str) -> torch.device:
    if name == "cpu-1thread":
        torch.set_num_threads(1)
        return torch.device("cpu")
    if name == "cpu-default":
        torch.set_num_threads(DEFAULT_THREADS)
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("mps not available")
        torch.set_num_threads(DEFAULT_THREADS)
        return torch.device("mps")
    raise ValueError(f"unknown device config {name!r}, expected one of {DEVICE_CONFIGS}")


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def mlp(hidden, device) -> nn.Module:
    layers, d = [], OBS_DIM
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, N_ACTIONS))
    return nn.Sequential(*layers).to(device)


def hid(hidden) -> str:
    return "x".join(map(str, hidden))


def row(benchmark, metric, value, device="", hidden="", batch="", workers=""):
    return {"benchmark": benchmark, "device": device, "hidden": hidden, "batch": batch,
            "workers": workers, "metric": metric, "value": float(value)}


def timed_repeats(fn, n: int, repeats: int, device=None) -> list[float]:
    """Seconds per call of fn, one value per repeat (each repeat = n calls)."""
    out = []
    for _ in range(repeats):
        if device is not None:
            sync(device)
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        if device is not None:
            sync(device)
        out.append((time.perf_counter() - t0) / n)
    return out


class Replay:
    """Minimal numpy ring buffer (CPU), like the real DQN agent will use."""

    def __init__(self, capacity: int, rng: np.random.Generator):
        self.obs = np.zeros((capacity, OBS_DIM), np.float32)
        self.next_obs = np.zeros((capacity, OBS_DIM), np.float32)
        self.act = np.zeros(capacity, np.int64)
        self.rew = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.pos, self.rng = capacity, 0, 0, rng

    def add(self, o, a, r, o2, d):
        i = self.pos
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.done[i] = o, a, r, o2, d
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def fill_random(self, n: int):
        for _ in range(n):
            self.add(self.rng.standard_normal(OBS_DIM), self.rng.integers(N_ACTIONS),
                     self.rng.standard_normal() * 1e-3, self.rng.standard_normal(OBS_DIM), 0.0)

    def sample(self, batch: int, device):
        idx = self.rng.integers(0, self.size, batch)
        return (torch.as_tensor(self.obs[idx], device=device), torch.as_tensor(self.act[idx], device=device),
                torch.as_tensor(self.rew[idx], device=device), torch.as_tensor(self.next_obs[idx], device=device),
                torch.as_tensor(self.done[idx], device=device))


class Learner:
    def __init__(self, hidden, device, lr=1e-4, gamma=0.99):
        self.online, self.target = mlp(hidden, device), mlp(hidden, device)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.gamma, self.device = gamma, device

    def update(self, obs, act, rew, next_obs, done) -> torch.Tensor:
        q = self.online(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_obs).max(dim=1).values
            y = rew + self.gamma * (1.0 - done) * next_q
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.opt.step()
        return loss  # no .item(): that would force a sync every update

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.online(x).argmax(dim=1).item())


# --- 1. env ---------------------------------------------------------------------------------------

def bench_env(cfg, env_factory, steps, repeats, n_resets):
    env = env_factory(cfg)
    set_seed(0)
    env.reset(seed=0)
    rng = np.random.default_rng(0)

    def run():
        for _ in range(steps):
            _, _, term, trunc, _ = env.step(int(rng.integers(N_ACTIONS)))
            if term or trunc:
                env.reset()

    run()  # warm-up
    per_step = []
    for _ in range(repeats):
        env.reset()
        t0 = time.perf_counter()
        run()
        per_step.append((time.perf_counter() - t0) / steps)
    t_reset = timed_repeats(lambda: env.reset(), 1, n_resets)
    env.close()
    return [row("env_step", "steps_per_s", 1.0 / statistics.median(per_step)),
            row("env_reset", "reset_ms", 1e3 * statistics.median(t_reset))]


# --- 2. action selection -----------------------------------------------------------------------------

def bench_action(device_name, hiddens, calls, repeats):
    device = setup_device(device_name)
    rows = []
    obs = np.random.default_rng(0).standard_normal(OBS_DIM).astype(np.float32)
    for hidden in hiddens:
        learner = Learner(hidden, device)
        timed_repeats(lambda: learner.act(obs), max(10, calls // 5), 1)  # warm-up
        t = timed_repeats(lambda: learner.act(obs), calls, repeats)  # .item() syncs every call
        rows.append(row("action_select", "latency_us", 1e6 * statistics.median(t), device_name, hid(hidden), 1))
    return rows


# --- 3. gradient updates -------------------------------------------------------------------------------

def bench_updates(device_name, hiddens, batches, repeats, target_s, quick):
    device = setup_device(device_name)
    rng = np.random.default_rng(0)
    buf = Replay(10_000, rng)
    buf.fill_random(10_000 if not quick else 300)
    rows = []
    for hidden in hiddens:
        for batch in batches:
            learner = Learner(hidden, device)
            on_dev = buf.sample(batch, device)
            variants = {"update": lambda: learner.update(*on_dev),
                        "update_h2d": lambda: learner.update(*buf.sample(batch, device))}
            for name, fn in variants.items():
                timed_repeats(fn, 3 if quick else 20, 1, device)  # warm-up
                if quick:
                    n = 3
                else:  # calibrate so one repeat takes about target_s
                    probe = timed_repeats(fn, 10, 1, device)[0]
                    n = max(10, int(target_s / probe))
                t = timed_repeats(fn, n, repeats, device)
                rows.append(row(name, "updates_per_s", 1.0 / statistics.median(t), device_name, hid(hidden), batch))
    return rows


# --- 4. end-to-end proxy ---------------------------------------------------------------------------------

def e2e_run(cfg, env_factory, device_name, steps, prefill, hidden=(128, 128), batch=128, train_every=4,
            target_every=1000, eps=0.1, seed=0, env=None, wall_clock=False):
    """Minimal DQN loop; returns (t_start, t_end) of the timed `steps` (after `prefill` untimed steps)."""
    device = setup_device(device_name)
    set_seed(seed)
    env = env if env is not None else env_factory(cfg)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    buf = Replay(100_000, rng)
    learner = Learner(list(hidden), device)
    clock = time.time if wall_clock else time.perf_counter

    def step_loop(n, learn):
        nonlocal obs
        for t in range(n):
            a = int(rng.integers(N_ACTIONS)) if (not learn or rng.random() < eps) else learner.act(obs)
            next_obs, r, term, trunc, _ = env.step(a)
            buf.add(obs, a, r, next_obs, float(term))
            obs = next_obs
            if term or trunc:
                obs, _ = env.reset()
            if learn and t % train_every == 0:
                learner.update(*buf.sample(batch, device))
            if learn and t % target_every == 0:
                learner.target.load_state_dict(learner.online.state_dict())

    step_loop(prefill, learn=False)
    step_loop(min(200, steps), learn=True)  # warm-up of the learning path (kernels, allocator)
    sync(device)
    t0 = clock()
    step_loop(steps, learn=True)
    sync(device)
    return t0, clock()


def bench_e2e(cfg, env_factory, device_name, steps, prefill, repeats):
    env = env_factory(cfg)
    rates = []
    for k in range(repeats):
        t0, t1 = e2e_run(cfg, env_factory, device_name, steps, prefill, seed=k, env=env)
        rates.append(steps / (t1 - t0))
    env.close()
    return [row("e2e", "env_steps_per_s", statistics.median(rates), device_name, "128x128", 128)]


# --- 5. parallel scaling ------------------------------------------------------------------------------

def _parallel_worker(cfg, env_factory, steps, prefill, seed, barrier, queue):
    # OMP_NUM_THREADS=1 is set by the parent before spawning (it must be in place before torch is imported)
    torch.set_num_threads(1)
    _relax_warnings()
    env = env_factory(cfg)
    barrier.wait()  # all workers start the timed loop together (setup/import time excluded)
    t0, t1 = e2e_run(cfg, env_factory, "cpu-1thread", steps, prefill, seed=seed, env=env, wall_clock=True)
    queue.put((t0, t1))


def bench_parallel(cfg, env_factory, workers_list, steps, prefill):
    ctx = mp.get_context("spawn")
    rows = []
    old = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"  # read by the children's torch import
    try:
        base = None  # per-process rate of an actual K=1 run; efficiency is only reported if 1 is in the list
        for k in sorted(workers_list):
            barrier, queue = ctx.Barrier(k), ctx.Queue()
            procs = [ctx.Process(target=_parallel_worker, args=(cfg, env_factory, steps, prefill, i, barrier, queue))
                     for i in range(k)]
            for p in procs:
                p.start()
            res = [queue.get(timeout=600) for _ in range(k)]
            for p in procs:
                p.join()
                if p.exitcode != 0:
                    raise RuntimeError(f"parallel worker exited with code {p.exitcode}")
            span = max(t1 for _, t1 in res) - min(t0 for t0, _ in res)
            agg = k * steps / span
            per = statistics.median(steps / (t1 - t0) for t0, t1 in res)
            if k == 1:
                base = per
            rows += [row("parallel", "aggregate_env_steps_per_s", agg, "cpu-1thread", "128x128", 128, k),
                     row("parallel", "per_process_env_steps_per_s", per, "cpu-1thread", "128x128", 128, k)]
            if base is not None:
                rows.append(row("parallel", "efficiency_vs_1", per / base, "cpu-1thread", "128x128", 128, k))
            print(f"  parallel K={k}: aggregate {agg:,.0f} steps/s, per process {per:,.0f}", flush=True)
    finally:
        if old is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = old
    return rows


# --- driver -----------------------------------------------------------------------------------------

def run(cfg, devices, workers, quick, env_factory=train_env_factory, log=print) -> pd.DataFrame:
    if quick:
        p = dict(env_steps=300, repeats=2, resets=3, calls=50, hiddens=[[64, 64]], batches=[64], target_s=0.0,
                 e2e_steps=200, prefill=150, par_steps=200)
    else:
        p = dict(env_steps=20_000, repeats=3, resets=20, calls=2_000, hiddens=[[64, 64], [128, 128], [256, 256]],
                 batches=[64, 256, 1024], target_s=0.25, e2e_steps=20_000, prefill=1_000, par_steps=40_000)
    rows = [row("meta", "torch_default_threads", DEFAULT_THREADS, "cpu-default")]
    t0 = time.perf_counter()
    log("[1/5] env throughput")
    rows += bench_env(cfg, env_factory, p["env_steps"], p["repeats"], p["resets"])
    log("[2/5] action selection latency")
    for d in devices:
        rows += bench_action(d, p["hiddens"], p["calls"], p["repeats"])
    log("[3/5] gradient updates")
    for d in devices:
        rows += bench_updates(d, p["hiddens"], p["batches"], p["repeats"], p["target_s"], quick)
    log("[4/5] end-to-end proxy")
    for d in devices:
        rows += bench_e2e(cfg, env_factory, d, p["e2e_steps"], p["prefill"], p["repeats"])
    if workers:
        log("[5/5] parallel scaling (cpu-1thread)")
        rows += bench_parallel(cfg, env_factory, workers, p["par_steps"], p["prefill"])
    torch.set_num_threads(DEFAULT_THREADS)
    rows.append(row("meta", "wall_time_s", time.perf_counter() - t0))
    return pd.DataFrame(rows, columns=COLUMNS)


def markdown(df: pd.DataFrame) -> str:
    out = []
    env = df[df.benchmark.isin(["env_step", "env_reset"])]
    out.append("### Env\n" + "\n".join(f"- {r.benchmark}: {r.value:,.2f} {r.metric}" for r in env.itertuples()))
    for bench, metric in [("action_select", "latency_us"), ("update", "updates_per_s"),
                          ("update_h2d", "updates_per_s"), ("e2e", "env_steps_per_s")]:
        sub = df[(df.benchmark == bench) & (df.metric == metric)]
        if len(sub):
            pv = sub.pivot_table(index=["hidden", "batch"], columns="device", values="value", sort=False)
            out.append(f"### {bench} ({metric})\n" + _md(pv))
    par = df[df.benchmark == "parallel"]
    if len(par):
        par = par.assign(workers=par.workers.astype(int))
        pv = par.pivot_table(index="workers", columns="metric", values="value")
        out.append("### parallel (cpu-1thread per process)\n" + _md(pv, digits=2))
    return "\n\n".join(out)


def _md(frame: pd.DataFrame, digits: int = 1) -> str:
    frame = frame.reset_index()
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in frame.itertuples(index=False):  # itertuples keeps int columns int (iterrows upcasts)
        cells = [f"{v:,.{digits}f}" if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None, env_factory=train_env_factory) -> pd.DataFrame:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/dqn_baseline.yaml")
    ap.add_argument("--out", default=None,
                    help="default results/benchmark.csv; with --quick results/benchmark_quick.csv (gitignored)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--devices", nargs="+", default=None, choices=DEVICE_CONFIGS,
                    help="default: all, mps only if available")
    ap.add_argument("--workers", nargs="*", type=int, default=None,
                    help="parallel-scaling K values (default 1 4 8 12 14 16 18; --quick: 1 2; empty: skip)")
    args = ap.parse_args(argv)
    _relax_warnings()  # in main/workers only, not at import, so importing bench has no side effect
    devices = args.devices or [d for d in DEVICE_CONFIGS if d != "mps" or torch.backends.mps.is_available()]
    workers = args.workers if args.workers is not None else ([1, 2] if args.quick else [1, 4, 8, 12, 14, 16, 18])
    print(f"{platform.platform()} | {platform.processor()} | cpu_count={os.cpu_count()} | python "
          f"{platform.python_version()} | torch {torch.__version__} (default threads {DEFAULT_THREADS}) | "
          f"mps={torch.backends.mps.is_available()}")
    df = run(load_cfg(args.config), devices, workers, args.quick, env_factory=env_factory)
    out = Path(args.out or ("results/benchmark_quick.csv" if args.quick else "results/benchmark.csv"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(markdown(df))
    print(f"\nwrote {out} ({len(df)} rows), wall time {df.loc[df.metric == 'wall_time_s', 'value'].iloc[0]:.0f}s")
    return df


if __name__ == "__main__":
    main()
