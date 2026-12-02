"""DQN (issue #1, Implementation): MLP Q-network, replay buffer, target network,
linear epsilon-greedy schedule, Huber loss, gradient-norm clipping. Two independent flags:
- double (cfg.agent.double): Double DQN target
  y = r + gamma * (1 - terminated) * Q_target(s', argmax_a Q_online(s', a)).
- dueling (cfg.agent.dueling): shared MLP trunk (cfg.agent.hidden), then a value head (1) and an
  advantage head (n_actions); Q = V + A - mean_a(A).
With both flags false the code path (network, RNG use, targets) is exactly the vanilla one.
Regularisation (W9), both off by default:
- dropout (cfg.agent.dropout, p in [0, 1)): nn.Dropout(p) after every hidden ReLU of the MLP
  (QNetwork, and the DuelingQNetwork trunk). With p == 0 no Dropout module is created, so the
  network, its state_dict keys and the RNG use are exactly as without the option.
  Dropout is active ONLY in the online network's Q(s, a) forward pass of the loss in update().
  The online network is otherwise kept in eval mode (update() switches it to train() for that one
  forward pass and back to eval() right after), and the target network is always in eval mode, so
  every action choice (act, greedy_action, q_values, choose_action_eval, ensembles) and Double
  DQN's argmax over next states run without dropout.
- weight_decay (cfg.agent.weight_decay >= 0): if > 0 the optimiser is torch.optim.AdamW(lr,
  weight_decay) (decoupled, on all parameters of the online network); 0 keeps torch.optim.Adam(lr).

    agent = DQNAgent(obs_dim, n_actions, DQNConfig.from_cfg(cfg, seed=seed))
    logs = train_dqn(agent, env, total_steps, seed=seed)

Conventions
- All step counters (learning_starts, train_freq, target_update, eps_decay_steps) count
  ENV STEPS (transitions stored), not gradient steps. The target network is hard-copied
  from the online network every `target_update` env steps.
- Bootstrapping uses `terminated` only. A `truncated` episode end (time limit, end of the
  trading data) still bootstraps from the true final next_obs returned by env.step().
- Every random draw (explore/exploit coin flip, random action, replay sampling) comes from
  the agent's own np.random.Generator seeded with cfg.seed; env.action_space.sample() is
  never used. Network init uses the torch global RNG: call set_seed(seed) before building
  the agent.
- Observations of any shape (e.g. gym-trading-env with env.windows = N returns (N, n_features))
  are flattened in C order (reshape(-1)) wherever the agent consumes them (acting, Q-values,
  replay buffer); obs_dim is their total size (obs_dim_of(space)). The network is the same MLP.
- Threads: for speed, the entrypoint (train.py / sweep worker / sanity script) must call
  torch.set_num_threads(1) (and set OMP_NUM_THREADS=1) before training; see README benchmark.
  This module does not change global torch settings.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import get_device, relax_warnings

# cfg["agent"] keys that belong to later tasks: accepted, but only their vanilla values work.
_FUTURE_KEYS = ("algo", "n_step")
CHECKPOINT_FORMAT = 1


@dataclass
class DQNConfig:
    hidden: list[int] = field(default_factory=lambda: [128, 128])
    lr: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 128
    buffer_size: int = 100_000
    learning_starts: int = 5_000      # env steps before the first gradient step
    train_freq: int = 4               # one gradient step every train_freq env steps
    target_update: int = 2_000        # hard target copy every target_update ENV steps
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 50_000     # linear decay over this many env steps, then eps_end
    grad_clip: float = 10.0           # max global grad norm
    double: bool = False              # Double DQN targets
    dueling: bool = False             # dueling head
    dropout: float = 0.0              # dropout after every hidden ReLU (loss forward pass only)
    weight_decay: float = 0.0         # > 0: AdamW with this decoupled weight decay; 0: Adam
    device: str = "cpu"
    seed: int = 0

    def __post_init__(self) -> None:
        def bad(msg):
            raise ValueError(f"invalid DQN config: {msg}")
        for k in ("train_freq", "target_update", "batch_size", "buffer_size", "eps_decay_steps"):
            if getattr(self, k) <= 0:
                bad(f"{k} must be > 0, got {getattr(self, k)}")
        if not self.lr > 0:
            bad(f"lr must be > 0, got {self.lr}")
        if not self.hidden or any(h <= 0 for h in self.hidden):
            bad(f"hidden sizes must be a non-empty list of positive ints, got {self.hidden}")
        if not 0.0 <= self.gamma <= 1.0:
            bad(f"gamma must be in [0, 1], got {self.gamma}")
        if self.batch_size > self.buffer_size:
            bad(f"batch_size ({self.batch_size}) > buffer_size ({self.buffer_size})")
        if self.learning_starts < 0:
            bad(f"learning_starts must be >= 0, got {self.learning_starts}")
        if not self.grad_clip > 0:
            bad(f"grad_clip must be > 0, got {self.grad_clip}")
        if not 0.0 <= self.dropout < 1.0:
            bad(f"dropout must be in [0, 1), got {self.dropout}")
        if not self.weight_decay >= 0.0 or not math.isfinite(self.weight_decay):
            bad(f"weight_decay must be a finite number >= 0, got {self.weight_decay}")

    @classmethod
    def from_cfg(cls, cfg: dict, seed: int | None = None) -> "DQNConfig":
        """Build from cfg["agent"] (+ cfg["train"]["device"]). Unknown agent keys raise
        ValueError (catches typos); the later-task flag n_step is accepted
        but raise NotImplementedError unless vanilla (false/false/1)."""
        agent = dict(cfg.get("agent", {}))
        algo = agent.get("algo", "dqn")
        if algo != "dqn":
            raise ValueError(f"DQNConfig needs agent.algo == 'dqn', got {algo!r}")
        if int(agent.get("n_step", 1)) != 1:
            raise NotImplementedError(f"n-step returns are not implemented yet (agent.n_step must be 1, "
                                      f"got {agent.get('n_step')})")
        names = {f.name for f in dataclasses.fields(cls)} - {"device", "seed"}
        unknown = set(agent) - names - set(_FUTURE_KEYS)
        if unknown:
            raise ValueError(f"unknown cfg.agent keys {sorted(unknown)}; known: {sorted(names | set(_FUTURE_KEYS))}")
        kwargs = {k: v for k, v in agent.items() if k in names}
        for k in ("double", "dueling"):
            if k in kwargs:
                if not isinstance(kwargs[k], bool):
                    raise ValueError(f"cfg.agent.{k} must be true or false, got {kwargs[k]!r}")
        for k in ("dropout", "weight_decay"):
            if isinstance(kwargs.get(k), bool):
                raise ValueError(f"cfg.agent.{k} must be a number, got {kwargs[k]!r}")
        if "hidden" in kwargs:
            kwargs["hidden"] = [int(h) for h in kwargs["hidden"]]
        for k in ("lr", "gamma", "eps_start", "eps_end", "grad_clip", "dropout", "weight_decay"):
            if k in kwargs:
                kwargs[k] = float(kwargs[k])
        for k in ("batch_size", "buffer_size", "learning_starts", "train_freq", "target_update",
                  "eps_decay_steps"):
            if k in kwargs:
                kwargs[k] = int(kwargs[k])
        kwargs["device"] = cfg.get("train", {}).get("device", "cpu")
        if seed is not None:
            kwargs["seed"] = int(seed)
        return cls(**kwargs)


def obs_dim_of(space) -> int:
    """Flattened size of an observation space (1-D: shape[0]; windowed (N, F): N * F)."""
    return int(np.prod(space.shape))


def flat_obs(obs) -> np.ndarray:
    """An observation as a 1-D float32 vector (C-order flatten; a no-op for 1-D observations)."""
    return np.asarray(obs, np.float32).reshape(-1)


def mlp_layers(obs_dim: int, hidden: list[int], dropout: float = 0.0) -> tuple[list[nn.Module], int]:
    """Hidden layers Linear -> ReLU (-> Dropout(p) if dropout > 0) and the last hidden size.
    dropout == 0 creates no Dropout module (layer indices / state_dict keys as without it)."""
    layers, d = [], obs_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    return layers, d


class QNetwork(nn.Module):
    """MLP obs -> Q-values, ReLU hidden layers (each followed by Dropout if dropout > 0), linear output."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int], dropout: float = 0.0):
        super().__init__()
        layers, d = mlp_layers(obs_dim, hidden, dropout)
        layers.append(nn.Linear(d, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """Dueling head: shared ReLU MLP trunk, value head (1) and advantage head (n_actions);
    Q = V + A - mean_a(A). Dropout (if dropout > 0) after every hidden ReLU of the trunk."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int], dropout: float = 0.0):
        super().__init__()
        layers, d = mlp_layers(obs_dim, hidden, dropout)
        self.trunk = nn.Sequential(*layers)
        self.value = nn.Linear(d, 1)
        self.advantage = nn.Linear(d, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x)
        a = self.advantage(z)
        return self.value(z) + a - a.mean(dim=1, keepdim=True)


def make_q_network(obs_dim: int, n_actions: int, cfg: "DQNConfig") -> nn.Module:
    """The Q-network of cfg, in eval mode (DQNAgent.update switches the online net to train()
    only for the loss forward pass)."""
    cls = DuelingQNetwork if cfg.dueling else QNetwork
    return cls(obs_dim, n_actions, cfg.hidden, cfg.dropout).eval()


class ReplayBuffer:
    """Preallocated numpy ring buffer of (obs, action, reward, next_obs, terminated)."""

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity, self.rng = int(capacity), rng
        self.obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), np.float32)
        self.action = np.zeros(self.capacity, np.int64)
        self.reward = np.zeros(self.capacity, np.float32)
        self.terminated = np.zeros(self.capacity, np.float32)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action, reward, next_obs, terminated) -> None:
        """obs / next_obs of any shape with obs_dim elements are stored flattened (C order)."""
        i = self.pos
        self.obs[i] = np.asarray(obs).reshape(-1)
        self.action[i] = action
        self.reward[i] = reward
        self.next_obs[i] = np.asarray(next_obs).reshape(-1)
        self.terminated[i] = float(terminated)
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        """Uniform with replacement, from the buffer's seeded generator."""
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {"obs": self.obs[idx], "action": self.action[idx], "reward": self.reward[idx],
                "next_obs": self.next_obs[idx], "terminated": self.terminated[idx]}


def dqn_targets(reward: torch.Tensor, terminated: torch.Tensor, next_q_target: torch.Tensor,
                gamma: float) -> torch.Tensor:
    """y = r + gamma * (1 - terminated) * max_a' Q_target(s', a'). Truncation is NOT an input:
    truncated transitions bootstrap like any non-terminal one."""
    return reward + gamma * (1.0 - terminated) * next_q_target.max(dim=1).values


def double_dqn_targets(reward: torch.Tensor, terminated: torch.Tensor, next_q_target: torch.Tensor,
                       next_q_online: torch.Tensor, gamma: float) -> torch.Tensor:
    """y = r + gamma * (1 - terminated) * Q_target(s', argmax_a Q_online(s', a)): the online
    network picks the action, the target network evaluates it."""
    a_star = next_q_online.argmax(dim=1, keepdim=True)
    return reward + gamma * (1.0 - terminated) * next_q_target.gather(1, a_star).squeeze(1)


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig, obs_shape=None):
        """obs_dim = flattened observation size (obs_dim_of(env.observation_space)); obs_shape is
        the env's raw observation shape, kept for information (default (obs_dim,))."""
        self.cfg = cfg
        self.obs_dim, self.n_actions = int(obs_dim), int(n_actions)
        self.obs_shape = tuple(int(d) for d in obs_shape) if obs_shape is not None else (self.obs_dim,)
        if int(np.prod(self.obs_shape)) != self.obs_dim:
            raise ValueError(f"obs_shape {self.obs_shape} has {int(np.prod(self.obs_shape))} elements, "
                             f"obs_dim is {self.obs_dim}")
        self.device = get_device(cfg.device)
        self.rng = np.random.default_rng(cfg.seed)
        self.q = make_q_network(self.obs_dim, self.n_actions, cfg).to(self.device)
        self.q_target = make_q_network(self.obs_dim, self.n_actions, cfg).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.requires_grad_(False)
        if cfg.weight_decay > 0:
            self.optimizer = torch.optim.AdamW(self.q.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        else:
            self.optimizer = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, self.obs_dim, self.rng)
        self.num_steps = 0      # env steps observed
        self.num_updates = 0    # gradient steps taken

    # --- acting -----------------------------------------------------------------------------
    def epsilon(self, step: int | None = None) -> float:
        """Linear from eps_start (step 0) to eps_end (step >= eps_decay_steps)."""
        t = self.num_steps if step is None else step
        c = self.cfg
        frac = min(max(t / c.eps_decay_steps, 0.0), 1.0)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def greedy_action(self, obs) -> int:
        x = torch.as_tensor(flat_obs(obs)[None], device=self.device)
        return int(self.q(x).argmax(dim=1).item())

    @torch.no_grad()
    def q_values(self, obs) -> np.ndarray:
        """Q(obs, .) of the online network as a float32 array of shape (n_actions,)."""
        x = torch.as_tensor(flat_obs(obs)[None], device=self.device)
        return self.q(x)[0].cpu().numpy()

    def choose_action_eval(self, state) -> int:
        """Greedy action (an index into cfg.env.positions) for evaluation: argmax Q, no
        exploration, no RNG. `state` is the raw observation the env returns."""
        return self.greedy_action(state)

    def act(self, obs, explore: bool) -> int:
        """epsilon-greedy if explore (coin flip and random action from self.rng), else argmax Q."""
        if explore and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(obs)

    # --- learning ---------------------------------------------------------------------------
    def update(self) -> dict[str, float]:
        """One DQN gradient step on a sampled minibatch; returns loss and mean Q(s, a)."""
        b = self.buffer.sample(self.cfg.batch_size)
        dev = self.device
        obs = torch.as_tensor(b["obs"], device=dev)
        action = torch.as_tensor(b["action"], device=dev)
        reward = torch.as_tensor(b["reward"], device=dev)
        next_obs = torch.as_tensor(b["next_obs"], device=dev)
        terminated = torch.as_tensor(b["terminated"], device=dev)

        # dropout (if any) only here; the online net is in eval mode everywhere else
        self.q.train()
        try:
            q_taken = self.q(obs).gather(1, action.unsqueeze(1)).squeeze(1)
        finally:
            self.q.eval()
        with torch.no_grad():
            next_q_target = self.q_target(next_obs)
            if self.cfg.double:
                y = double_dqn_targets(reward, terminated, next_q_target, self.q(next_obs), self.cfg.gamma)
            else:
                y = dqn_targets(reward, terminated, next_q_target, self.cfg.gamma)
        loss = F.smooth_l1_loss(q_taken, y)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.num_updates += 1
        return {"loss": float(loss.item()), "q_mean": float(q_taken.detach().mean().item())}

    # --- checkpoints ------------------------------------------------------------------------
    def save(self, path) -> None:
        """Write the online Q-network weights + DQNConfig + obs_dim (+ obs_shape) + n_actions (+ step counters)
        with torch.save. Replay buffer, optimizer and target network are not saved: a loaded
        agent is for evaluation (choose_action_eval), not for resuming training."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format": CHECKPOINT_FORMAT,
            "algo": "dqn",
            "config": dataclasses.asdict(self.cfg),
            "obs_dim": self.obs_dim,
            "obs_shape": list(self.obs_shape),
            "n_actions": self.n_actions,
            "num_steps": self.num_steps,
            "num_updates": self.num_updates,
            "q_state_dict": {k: v.detach().cpu().clone() for k, v in self.q.state_dict().items()},
        }, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "DQNAgent":
        """Rebuild an agent from save(): identical greedy actions. The target network is set
        to the online weights. Does not touch the global torch RNG (network init is forked).
        The saved DQNConfig restores the architecture (dueling) and the double flag; checkpoints
        written before these flags existed have no such keys and load as vanilla DQN; checkpoints
        without obs_shape (written before windowed observations) get obs_shape = (obs_dim,);
        checkpoints without dropout / weight_decay (written before W9) load with 0.0 (the
        DQNConfig defaults). The loaded networks are in eval mode."""
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        if ckpt.get("format") != CHECKPOINT_FORMAT or ckpt.get("algo") != "dqn":
            raise ValueError(f"{path}: not a DQN checkpoint (format {ckpt.get('format')!r}, "
                             f"algo {ckpt.get('algo')!r})")
        cfg = DQNConfig(**{**ckpt["config"], "device": device})
        with torch.random.fork_rng(devices=[]):
            agent = cls(ckpt["obs_dim"], ckpt["n_actions"], cfg, obs_shape=ckpt.get("obs_shape"))
        agent.q.load_state_dict(ckpt["q_state_dict"])
        agent.q.eval()
        agent.sync_target()
        agent.num_steps, agent.num_updates = int(ckpt["num_steps"]), int(ckpt["num_updates"])
        return agent

    def sync_target(self) -> None:
        self.q_target.load_state_dict(self.q.state_dict())

    def observe(self, obs, action, reward, next_obs, terminated) -> dict[str, float] | None:
        """Store one transition and run the schedule: a gradient step every train_freq env steps
        once num_steps >= learning_starts, a hard target copy every target_update env steps.
        Returns the update's stats, or None if no gradient step was taken."""
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.num_steps += 1
        c = self.cfg
        out = None
        if self.num_steps >= c.learning_starts and self.num_steps % c.train_freq == 0:
            out = self.update()
        if self.num_steps % c.target_update == 0:
            self.sync_target()
        return out


def train_dqn(agent: DQNAgent, env, total_steps: int, *, seed: int, log_every: int = 1000,
              eval_fn: Callable[[DQNAgent], dict] | None = None, eval_every: int | None = None,
              on_eval: Callable[[int, dict, DQNAgent], Any] | None = None,
              verbose: bool = False, stop_on_nonfinite: bool = False) -> dict[str, Any]:
    """Generic DQN training loop over `total_steps` env steps.

    The first reset is env.reset(seed=seed); later resets pass no seed. Their randomness then
    comes from the env: gym-trading-env draws the random start / initial position from the
    GLOBAL np.random (covered by set_seed), CartPole from its own env.np_random (seeded by the
    first reset).

    Build the envs (make_env, or anything else importing gym_trading_env.environments) BEFORE
    calling train_dqn: that import (re)installs warnings.filterwarnings("error"), and train_dqn
    relaxes the filters only once, at its start.
    eval_fn(agent) -> dict of metrics is called every eval_every env steps; on_eval(step, result,
    agent) is then called (e.g. best-checkpointing). Call set_seed(seed) and
    torch.set_num_threads(1) before this (entrypoint's job).

    stop_on_nonfinite: stop as soon as a gradient step returns a non-finite loss or mean Q
    (divergence); logs["stopped"] then holds {"step", "reason"} and logs["steps_done"] is the step it stopped at.

    Returns {"episodes": [...], "train": [...], "evals": [...], "wall_time_s": float,
             "steps_done": int, "stopped": dict | None}:
      episodes: step, episode, episode_return, episode_length, epsilon, loss, q_mean
                (loss / q_mean = mean over the gradient steps taken during that episode, NaN if none)
      train:    every log_every env steps: step, epsilon, loss, q_mean (means since the last row),
                episodes, steps_per_s
      evals:    step + whatever eval_fn returned
    """
    relax_warnings()  # gym_trading_env makes every warning an error, process-wide
    logs: dict[str, Any] = {"episodes": [], "train": [], "evals": []}
    obs, _ = env.reset(seed=seed)
    ep_return, ep_len, episode = 0.0, 0, 0
    ep_loss, ep_q = [], []
    win_loss, win_q = [], []
    logs["stopped"] = None
    t0 = t_last = time.perf_counter()
    step = 0

    for step in range(1, total_steps + 1):
        action = agent.act(obs, explore=True)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        stats = agent.observe(obs, action, reward, next_obs, terminated)
        if stats is not None:
            ep_loss.append(stats["loss"]); ep_q.append(stats["q_mean"])
            win_loss.append(stats["loss"]); win_q.append(stats["q_mean"])
            if stop_on_nonfinite and not (math.isfinite(stats["loss"]) and math.isfinite(stats["q_mean"])):
                logs["stopped"] = {"step": step, "reason": f"non-finite loss/Q at env step {step}: "
                                                         f"loss={stats['loss']}, q_mean={stats['q_mean']}"}
                break
        ep_return += float(reward)
        ep_len += 1
        obs = next_obs

        if terminated or truncated:
            logs["episodes"].append({
                "step": step, "episode": episode, "episode_return": ep_return, "episode_length": ep_len,
                "epsilon": agent.epsilon(), "loss": _mean(ep_loss), "q_mean": _mean(ep_q)})
            episode += 1
            ep_return, ep_len, ep_loss, ep_q = 0.0, 0, [], []
            obs, _ = env.reset()

        if log_every and step % log_every == 0:
            now = time.perf_counter()
            row = {"step": step, "epsilon": agent.epsilon(), "loss": _mean(win_loss), "q_mean": _mean(win_q),
                   "episodes": episode, "steps_per_s": log_every / max(now - t_last, 1e-9)}
            logs["train"].append(row)
            win_loss, win_q, t_last = [], [], now
            if verbose:
                last = logs["episodes"][-1]["episode_return"] if logs["episodes"] else float("nan")
                print(f"step {step:>8d}  eps {row['epsilon']:.3f}  loss {row['loss']:.4f}  "
                      f"q {row['q_mean']:.3f}  last_return {last:.2f}  {row['steps_per_s']:.0f} steps/s",
                      flush=True)

        if eval_fn is not None and eval_every and step % eval_every == 0:
            result = eval_fn(agent)
            logs["evals"].append({"step": step, **result})
            if on_eval is not None:
                on_eval(step, result, agent)

    logs["wall_time_s"] = time.perf_counter() - t0
    logs["steps_done"] = step
    return logs


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else math.nan
