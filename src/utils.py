"""Seeding and device selection (issue #1, Setup)."""

from __future__ import annotations

import random

import numpy as np
import torch

DEVICES = ("cpu", "mps", "auto")


def set_seed(seed: int) -> None:
    """Seed python `random`, the GLOBAL `np.random` and torch (CPU and MPS).

    The global `np.random` matters: gym-trading-env draws the random initial
    position and the random episode start from it, not from the env's own RNG.
    This does NOT seed the environment itself: also call `env.reset(seed=seed)`
    (and seed any `np.random.default_rng` you use for exploration).
    If you use `env.action_space.sample()`, also call `env.action_space.seed(seed)`:
    the action space has its own RNG that none of the above seeds.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the MPS generator


def get_device(name: str = "cpu") -> torch.device:
    """"cpu", "mps" (error if unavailable) or "auto" (mps if available, else cpu)."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("device 'mps' requested but torch.backends.mps.is_available() is False "
                               "(needs Apple Silicon and an MPS-enabled PyTorch build); use 'cpu' or 'auto'")
        return torch.device("mps")
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    raise ValueError(f"unknown device {name!r}, expected one of {DEVICES}")
