"""Non-RL baselines (contract: issue #2, point 9).

Every baseline implements ``choose_action_eval(state) -> int``, an index into
``cfg["env"]["positions"]``. None of them trains. Indices are looked up from the cfg positions,
never hard-coded, so they stay correct for any positions list that contains the values used.

- ``BuyAndHold(cfg)``: always the index of position 1.
- ``AlwaysFlat(cfg)``: always the index of position 0.
- ``RandomAgent(cfg, seed)``: a uniform random index from its own ``np.random.default_rng(seed)``.
- ``MACrossover(cfg, normalizer_path=None)``: long (position 1) when SMA(24) > SMA(168), else
  flat (position 0), read from the observation (needs the ``technical`` feature set).

``make_baseline(name, cfg, **kw)`` builds one by its ``BASELINES`` name.
"""

from __future__ import annotations

import numpy as np

from src.envs import resolve_normalizer_path
from src.splits import feature_names, load_norm_stats

N_DYNAMIC_FEATURES = 2  # the env appends position-related features after the feature_* columns


def _positions(cfg) -> list:
    return list(cfg["env"]["positions"])


def position_index(cfg, value) -> int:
    """Index of the position ``value`` in cfg["env"]["positions"]; ValueError if absent."""
    positions = _positions(cfg)
    if value not in positions:
        raise ValueError(f"position {value} is not in cfg.env.positions {positions}")
    return positions.index(value)


class BuyAndHold:
    """Always the index of position 1 (fully long)."""

    def __init__(self, cfg):
        self.action = position_index(cfg, 1)

    def choose_action_eval(self, state) -> int:
        return self.action


class AlwaysFlat:
    """Always the index of position 0 (all cash)."""

    def __init__(self, cfg):
        self.action = position_index(cfg, 0)

    def choose_action_eval(self, state) -> int:
        return self.action


class RandomAgent:
    """Uniform random position index, from its own generator: reproducible for a given seed,
    independent of the global numpy RNG."""

    def __init__(self, cfg, seed=0):
        self.n_actions = len(_positions(cfg))
        self.rng = np.random.default_rng(seed)

    def choose_action_eval(self, state) -> int:
        return int(self.rng.integers(self.n_actions))


class MACrossover:
    """Long (index of position 1) when SMA(24) > SMA(168) of the close, else flat (index of 0).

    The signal is read from the observation's ``feature_close_sma_24`` and ``feature_close_sma_168``
    columns (located through ``feature_names(cfg)``; the ``technical`` feature set). With
    f_k = close / SMA_k - 1 and close > 0: SMA24 > SMA168 <=> (1 + f168) > (1 + f24) <=> f168 > f24.
    A tie is flat.

    If ``cfg["data"]["normalize"]``, the z-score is undone with the train-fitted stats of
    ``load_norm_stats(normalizer_path)`` (``normalizer_path`` defaults to
    ``cfg["data"]["normalizer_path"]``; a relative path is resolved against the repo root, as in
    ``make_env``). With ``data.clip`` the de-normalised value is exact only inside the clip
    range: a clipped feature de-normalises to the clip bound, so the signal can be wrong on
    those steps.

    Observations are 1-D (n_features + 2) or 2-D (windows, n_features + 2); the last row is the
    current step, and the 2 trailing dynamic features are ignored.
    """

    FEATURES = ("feature_close_sma_24", "feature_close_sma_168")

    def __init__(self, cfg, normalizer_path=None):
        names = feature_names(cfg)
        missing = [f for f in self.FEATURES if f not in names]
        if missing:
            raise ValueError(f"MACrossover needs {missing} in the observation: use data.feature_set "
                             f"'technical' (got {cfg['data'].get('feature_set', 'default')!r})")
        self.i24, self.i168 = names.index(self.FEATURES[0]), names.index(self.FEATURES[1])
        self.n_features = len(names)
        self.long, self.flat = position_index(cfg, 1), position_index(cfg, 0)
        self.mean = np.zeros(2)
        self.std = np.ones(2)
        if cfg["data"].get("normalize", False):
            path = normalizer_path if normalizer_path is not None else cfg["data"].get("normalizer_path")
            if not path:
                raise ValueError("cfg.data.normalize is true: MACrossover needs normalizer_path (the "
                                 "training run's normalizer.json) to undo the z-score")
            stats = load_norm_stats(resolve_normalizer_path(path))
            for key in ("mean", "std"):
                absent = [f for f in self.FEATURES if f not in stats[key]]
                if absent:
                    raise ValueError(f"{path}: {key} has no stats for {absent}")
            self.mean = np.array([stats["mean"][f] for f in self.FEATURES], dtype=float)
            self.std = np.array([stats["std"][f] for f in self.FEATURES], dtype=float)

    def ratios(self, state) -> tuple[float, float]:
        """(f24, f168) = close / SMA - 1, de-normalised, from the observation's current row."""
        row = np.asarray(state, dtype=float)
        if row.ndim == 2:
            row = row[-1]
        if row.ndim != 1 or row.shape[0] != self.n_features + N_DYNAMIC_FEATURES:
            raise ValueError(f"expected an observation row of {self.n_features + N_DYNAMIC_FEATURES} "
                             f"values, got shape {np.shape(state)}")
        f24, f168 = row[[self.i24, self.i168]] * self.std + self.mean
        return float(f24), float(f168)

    def signal(self, state) -> bool:
        """True when SMA(24) > SMA(168)."""
        f24, f168 = self.ratios(state)
        return f168 > f24

    def choose_action_eval(self, state) -> int:
        return self.long if self.signal(state) else self.flat


BASELINES = {
    "buy_and_hold": BuyAndHold,
    "always_flat": AlwaysFlat,
    "random": RandomAgent,
    "ma_crossover": MACrossover,
}


def make_baseline(name: str, cfg, **kw):
    """BASELINES[name](cfg, **kw); ValueError for an unknown name."""
    if name not in BASELINES:
        raise ValueError(f"unknown baseline {name!r}, expected one of {list(BASELINES)}")
    return BASELINES[name](cfg, **kw)
