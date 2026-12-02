"""Seed ensemble for evaluation only (issue #1 nice-to-have, W6/W7): no training.

    agent = EnsembleAgent.from_paths(["runs/.../seed0/model_final.pt", ...], mode="mean_q")
    agent.choose_action_eval(state)

Modes:
- "mean_q" (default): argmax_a of the MEAN of the members' Q(state, a); ties -> lowest index.
- "vote": every member votes for its own greedy action (argmax of its Q, ties -> lowest index);
  the action with the most votes wins. Ties between the most-voted actions go to the one with the
  highest mean Q over members, then to the lowest index.

Members must expose obs_dim, n_actions and q_values(state) -> array (n_actions,) (DQNAgent does);
all members must have the same obs_dim and n_actions, else ValueError. Lowest-index tie-breaking
(np.argmax) matches DQNAgent.choose_action_eval (torch argmax).

MeanQEnsembleAgent / VoteEnsembleAgent: the same class with the mode fixed (used by src.final /
src.run_eval for the final agent).

seed_spec / ensemble_dir_name: output naming shared by src.ensemble_eval and src.ensemble_report.
"""

from __future__ import annotations

import numpy as np

MODES = ("mean_q", "vote")
LEGACY_SEEDS = (0, 1, 2, 3, 4)


class EnsembleAgent:
    def __init__(self, agents, mode: str = "mean_q"):
        agents = list(agents)
        if not agents:
            raise ValueError("EnsembleAgent needs at least one member")
        if mode not in MODES:
            raise ValueError(f"unknown ensemble mode {mode!r}; expected one of {MODES}")
        dims = {(int(a.obs_dim), int(a.n_actions)) for a in agents}
        if len(dims) != 1:
            raise ValueError(f"ensemble members differ in (obs_dim, n_actions): {sorted(dims)}")
        self.agents = agents
        self.mode = mode
        self.obs_dim, self.n_actions = dims.pop()

    def member_q_values(self, state) -> np.ndarray:
        """Q(state, .) of every member, shape (n_members, n_actions)."""
        qs = np.stack([np.asarray(a.q_values(state), dtype=np.float64).reshape(-1) for a in self.agents])
        if qs.shape[1] != self.n_actions:
            raise ValueError(f"members returned {qs.shape[1]} Q-values, expected {self.n_actions}")
        return qs

    def q_values(self, state) -> np.ndarray:
        """Mean over members of Q(state, .), shape (n_actions,) (whatever the mode)."""
        return self.member_q_values(state).mean(axis=0)

    def votes(self, state) -> np.ndarray:
        """Number of members whose greedy action is a, shape (n_actions,)."""
        return np.bincount(self.member_q_values(state).argmax(axis=1), minlength=self.n_actions)

    def choose_action_eval(self, state) -> int:
        """Greedy ensemble action; an index into cfg.env.positions."""
        qs = self.member_q_values(state)
        mean_q = qs.mean(axis=0)
        if self.mode == "mean_q":
            return int(np.argmax(mean_q))
        votes = np.bincount(qs.argmax(axis=1), minlength=self.n_actions)
        tied = np.flatnonzero(votes == votes.max())
        return int(tied[np.argmax(mean_q[tied])])

    @classmethod
    def from_paths(cls, paths, device: str = "cpu", mode: str = "mean_q") -> "EnsembleAgent":
        """Load every DQN checkpoint (DQNAgent.load) as a member."""
        from src.agents.dqn import DQNAgent
        return cls([DQNAgent.load(p, device=device) for p in paths], mode=mode)


class _FixedModeEnsembleAgent(EnsembleAgent):
    """EnsembleAgent whose mode is fixed by the subclass (MODE)."""
    MODE: str = ""

    def __init__(self, agents, mode: str | None = None):
        if mode not in (None, self.MODE):
            raise ValueError(f"{type(self).__name__} is mode {self.MODE!r}, got {mode!r}")
        super().__init__(agents, mode=self.MODE)

    @classmethod
    def from_paths(cls, paths, device: str = "cpu", mode: str | None = None):
        return super().from_paths(paths, device=device, mode=cls.MODE if mode is None else mode)


class MeanQEnsembleAgent(_FixedModeEnsembleAgent):
    """EnsembleAgent with mode "mean_q" fixed (the final agent's mean-Q variant)."""
    MODE = "mean_q"


class VoteEnsembleAgent(_FixedModeEnsembleAgent):
    """EnsembleAgent with mode "vote" fixed (the final agent's vote variant)."""
    MODE = "vote"


ENSEMBLE_CLASSES = {"mean_q": MeanQEnsembleAgent, "vote": VoteEnsembleAgent}


def seed_spec(seeds) -> str:
    """'lo-hi' for a contiguous set of >= 2 seeds, the seed for one, else the sorted seeds joined by '_'."""
    s = sorted({int(x) for x in seeds})
    if not s:
        raise ValueError("empty seed set")
    if len(s) == 1:
        return str(s[0])
    if s == list(range(s[0], s[-1] + 1)):
        return f"{s[0]}-{s[-1]}"
    return "_".join(map(str, s))


def ensemble_dir_name(weights: str, mode: str, seeds) -> str:
    """ensemble_<weights> for the original variant (mean_q of seeds 0-4, kept for backwards
    compatibility), else ensemble_<weights>_<mode>_s<seed-spec>."""
    if mode not in MODES:
        raise ValueError(f"unknown ensemble mode {mode!r}; expected one of {MODES}")
    if mode == "mean_q" and sorted({int(x) for x in seeds}) == list(LEGACY_SEEDS):
        return f"ensemble_{weights}"
    return f"ensemble_{weights}_{mode}_s{seed_spec(seeds)}"
