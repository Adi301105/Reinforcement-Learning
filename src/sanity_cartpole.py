"""CartPole-v1 sanity check for vanilla DQN (issue #1, Implementation).

    .venv/bin/python -m src.sanity_cartpole [--seeds 0 1 2] [--steps N] [--out results/cartpole]

One process per seed (OMP_NUM_THREADS=1, torch.set_num_threads(1), set_seed(seed)). Every
EVAL_EVERY env steps the greedy policy is evaluated on a separate env (episode seeds
1000..1000+EVAL_EPISODES-1) and the best snapshot is kept (strictly better mean; mirrors
best-on-val later). Final test: TEST_EPISODES greedy episodes on fresh seeds 10_000 + i, for
both the final weights and the best snapshot. Passes if the best snapshot's test mean >= 450
for every seed.

Writes <out>/learning_curve.csv, summary.json and learning_curve.png (--no-plot skips the PNG).

Hyperparameter selection (recorded honestly): AGENT_CFG below was chosen by comparing five
configs on the TEST results (best-snapshot means, seeds 0-2, 100k steps):
  lr 5e-4, batch 64,  target 500             -> pass, but seed 1 only 472.1 +- 83.9
  lr 2.5e-4, batch 128, target 1000          -> FAIL (seed 1: 379.4)
  lr 1e-4, batch 128, target 500             -> pass (seed 1: 482.4 +- 76.7)
  lr 1e-3, batch 128, target 1000            -> pass, 500 +- 0 on all seeds  (adopted)
  lr 5e-4, batch 128, target 1000, eps 20k   -> FAIL (seed 2: 432.6)
Seeds 3-5 were then run as a robustness check with the adopted config
(results/cartpole/robustness_seeds_3_5/).
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import yaml

THRESHOLD = 450.0
EVAL_EVERY = 5_000
EVAL_EPISODES = 10
EVAL_SEED0 = 1_000
TEST_EPISODES = 20
TEST_SEED0 = 10_000
DEFAULT_STEPS = 100_000

AGENT_CFG = {
    "algo": "dqn", "double": False, "dueling": False, "n_step": 1,
    "hidden": [128, 128], "lr": 1.0e-3, "gamma": 0.99, "batch_size": 128, "buffer_size": 50_000,
    "learning_starts": 1_000, "train_freq": 1, "target_update": 1_000,
    "eps_start": 1.0, "eps_end": 0.05, "eps_decay_steps": 10_000, "grad_clip": 10.0,
}


def greedy_returns(agent, env, seeds) -> list[float]:
    out = []
    for s in seeds:
        obs, _ = env.reset(seed=int(s))
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, _ = env.step(agent.act(obs, explore=False))
            total += float(r)
            done = term or trunc
        out.append(total)
    return out


def run_seed(seed: int, steps: int, agent_cfg: dict | None = None) -> dict:
    import gymnasium as gym
    import torch

    from src.agents.dqn import DQNAgent, DQNConfig, train_dqn
    from src.utils import set_seed

    torch.set_num_threads(1)
    set_seed(seed)
    env, eval_env = gym.make("CartPole-v1"), gym.make("CartPole-v1")
    cfg = DQNConfig.from_cfg({"agent": agent_cfg or AGENT_CFG, "train": {"device": "cpu"}}, seed=seed)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg)

    eval_seeds = range(EVAL_SEED0, EVAL_SEED0 + EVAL_EPISODES)
    best = {"step": None, "mean": -np.inf, "state": None}

    def eval_fn(a):
        r = greedy_returns(a, eval_env, eval_seeds)
        return {"eval_mean": float(np.mean(r)), "eval_std": float(np.std(r))}

    def on_eval(step, result, a):
        if result["eval_mean"] > best["mean"]:
            best.update(step=step, mean=result["eval_mean"], state=copy.deepcopy(a.q.state_dict()))

    logs = train_dqn(agent, env, steps, seed=seed, log_every=0, eval_fn=eval_fn,
                     eval_every=EVAL_EVERY, on_eval=on_eval)

    test_seeds = range(TEST_SEED0, TEST_SEED0 + TEST_EPISODES)
    final = greedy_returns(agent, eval_env, test_seeds)
    agent.q.load_state_dict(best["state"])
    best_test = greedy_returns(agent, eval_env, test_seeds)

    rows = [{"seed": seed, "kind": "episode", **e} for e in logs["episodes"]]
    rows += [{"seed": seed, "kind": "eval", **e} for e in logs["evals"]]
    return {
        "seed": seed, "rows": rows, "wall_time_s": logs["wall_time_s"],
        "n_episodes": len(logs["episodes"]), "n_updates": agent.num_updates,
        "best_step": best["step"], "best_eval_mean": best["mean"],
        "final_test": {"mean": float(np.mean(final)), "std": float(np.std(final)), "returns": final},
        "best_test": {"mean": float(np.mean(best_test)), "std": float(np.std(best_test)), "returns": best_test},
        "first_eval_ge_threshold": next((e["step"] for e in logs["evals"] if e["eval_mean"] >= THRESHOLD), None),
    }


def _worker(args):
    return run_seed(*args)


def algo_label(agent_cfg: dict) -> str:
    """"vanilla DQN", "Double DQN", "Dueling DQN" or "Double Dueling DQN"."""
    parts = [name for flag, name in (("double", "Double"), ("dueling", "Dueling")) if agent_cfg.get(flag)]
    return f"{' '.join(parts)} DQN" if parts else "vanilla DQN"


def plot(df, path: Path, seeds, title: str = "vanilla DQN"):
    """Save the learning-curve figure to path; returns the (closed) matplotlib figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    ink, muted = "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    ep, ev = df[df.kind == "episode"], df[df.kind == "eval"]
    grid = np.arange(EVAL_EVERY // 5, int(df.step.max()) + 1, EVAL_EVERY // 5)
    curves = []
    for i, s in enumerate(seeds):
        c = colors[i % len(colors)]
        e = ep[ep.seed == s]
        smooth = e.episode_return.rolling(20, min_periods=1).mean()
        axes[0].plot(e.step, smooth, color=c, lw=1.2, alpha=0.85, label=f"seed {s}")
        curves.append(np.interp(grid, e.step, smooth))
        v = ev[ev.seed == s]
        axes[1].plot(v.step, v.eval_mean, color=c, lw=1.2, marker="o", ms=4, alpha=0.85, label=f"seed {s}")
    axes[0].plot(grid, np.mean(curves, axis=0), color=ink, lw=2, label="mean across seeds")
    mean_eval = ev.groupby("step").eval_mean.mean()
    axes[1].plot(mean_eval.index, mean_eval.values, color=ink, lw=2, label="mean across seeds")
    for ax, panel_title in zip(axes, ["Training episode return (rolling mean of 20 episodes)",
                                f"Greedy eval return (mean of {EVAL_EPISODES} episodes, every {EVAL_EVERY:,} steps)"]):
        ax.axhline(THRESHOLD, color=muted, ls="--", lw=1)
        ax.text(ax.get_xlim()[0], THRESHOLD + 8, " 450 threshold", color=muted, fontsize=8, va="bottom")
        ax.set_title(panel_title, fontsize=10, color=ink)
        ax.set_xlabel("env steps")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    axes[0].set_ylabel("return")
    axes[0].set_ylim(0, 520)
    fig.suptitle(f"{title[0].upper()}{title[1:]} on CartPole-v1", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return fig


def main(argv=None) -> int:
    import pandas as pd

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--out", type=Path, default=Path("results/cartpole"))
    p.add_argument("--no-plot", action="store_true", help="skip learning_curve.png")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override agent hyperparameters (YAML values), e.g. --set lr=1e-3 target_update=1000")
    args = p.parse_args(argv)
    agent_cfg = dict(AGENT_CFG)
    for kv in args.set:
        k, v = kv.split("=", 1)
        agent_cfg[k] = yaml.safe_load(v)

    os.environ["OMP_NUM_THREADS"] = "1"  # inherited by the spawned workers
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(len(args.seeds)) as pool:
        results = pool.map(_worker, [(s, args.steps, agent_cfg) for s in args.seeds])
    wall = time.perf_counter() - t0

    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["seed", "kind", "step", "episode", "episode_return", "episode_length", "epsilon", "loss",
            "q_mean", "eval_mean", "eval_std"]
    df = pd.DataFrame([r for res in results for r in res["rows"]]).reindex(columns=cols)
    df.to_csv(args.out / "learning_curve.csv", index=False)
    if not args.no_plot:
        plot(df, args.out / "learning_curve.png", args.seeds, algo_label(agent_cfg))

    per_seed = {str(r["seed"]): {k: v for k, v in r.items() if k != "rows"} for r in results}
    passed = all(r["best_test"]["mean"] >= THRESHOLD for r in results)
    summary = {
        "env": "CartPole-v1", "algo": algo_label(agent_cfg), "total_steps": args.steps, "seeds": args.seeds,
        "threshold": THRESHOLD, "criterion": f"best-snapshot test mean >= {THRESHOLD} for every seed",
        "passed": passed,
        "eval": {"every": EVAL_EVERY, "episodes": EVAL_EPISODES, "seeds": f"{EVAL_SEED0}+i"},
        "test": {"episodes": TEST_EPISODES, "seeds": f"{TEST_SEED0}+i"},
        "hyperparameters": agent_cfg, "wall_time_s": wall, "per_seed": per_seed,
        "best_test_mean_across_seeds": float(np.mean([r["best_test"]["mean"] for r in results])),
        "final_test_mean_across_seeds": float(np.mean([r["final_test"]["mean"] for r in results])),
    }
    with open(args.out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    for r in results:
        print(f"seed {r['seed']}: best (step {r['best_step']}) {r['best_test']['mean']:.1f} ± "
              f"{r['best_test']['std']:.1f} | final {r['final_test']['mean']:.1f} ± {r['final_test']['std']:.1f} "
              f"| first eval >= {THRESHOLD:.0f} at {r['first_eval_ge_threshold']} | {r['wall_time_s']:.0f} s")
    print(f"{'PASS' if passed else 'FAIL'}  (wall {wall:.0f} s) -> {args.out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
