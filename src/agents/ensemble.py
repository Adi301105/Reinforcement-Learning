"""Seed ensemble for evaluation only (issue #1 nice-to-have, W6): no training.

    agent = EnsembleAgent.from_paths(["runs/.../seed0/model_final.pt", ...])
    agent.choose_action_eval(state)   # argmax_a of the MEAN of the members' Q(state, a)

Members must expose obs_dim, n_actions and q_values(state) -> array (n_actions,) (DQNAgent does);
all members must have the same obs_dim and n_actions, else ValueError. Ties go to the lowest
action index (np.argmax), as in DQNAgent.choose_action_eval (torch argmax).
"""

from __future__ import annotations

import numpy as np


class EnsembleAgent:
    def __init__(self, agents):
        agents = list(agents)
        if not agents:
            raise ValueError("EnsembleAgent needs at least one member")
        dims = {(int(a.obs_dim), int(a.n_actions)) for a in agents}
        if len(dims) != 1:
            raise ValueError(f"ensemble members differ in (obs_dim, n_actions): {sorted(dims)}")
        self.agents = agents
        self.obs_dim, self.n_actions = dims.pop()

    def q_values(self, state) -> np.ndarray:
        """Mean over members of Q(state, .), shape (n_actions,)."""
        qs = np.stack([np.asarray(a.q_values(state), dtype=np.float64).reshape(-1) for a in self.agents])
        if qs.shape[1] != self.n_actions:
            raise ValueError(f"members returned {qs.shape[1]} Q-values, expected {self.n_actions}")
        return qs.mean(axis=0)

    def choose_action_eval(self, state) -> int:
        """Greedy on the mean Q-values; an index into cfg.env.positions."""
        return int(np.argmax(self.q_values(state)))

    @classmethod
    def from_paths(cls, paths, device: str = "cpu") -> "EnsembleAgent":
        """Load every DQN checkpoint (DQNAgent.load) as a member."""
        from src.agents.dqn import DQNAgent
        return cls([DQNAgent.load(p, device=device) for p in paths])
