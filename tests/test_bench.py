"""Smoke test for src/bench.py (--quick) on synthetic data (offline, a few seconds)."""

import math

import pandas as pd
import pytest
import torch
import yaml

from src import bench, envs, splits
from tests.test_stubs import FakeLoader, small_cfg, synthetic_ohlcv


def fake_env_factory(cfg):
    """Train env on synthetic data; module level so the spawned parallel workers can use it too."""
    if not isinstance(splits._load_raw, FakeLoader):  # true in spawned workers only
        splits._load_raw = FakeLoader(synthetic_ohlcv())
    return envs.make_env(cfg, "train")


@pytest.fixture
def loader(monkeypatch):
    splits._build_splits.cache_clear()
    monkeypatch.setattr(splits, "_load_raw", FakeLoader(synthetic_ohlcv()))
    yield
    splits._build_splits.cache_clear()


def test_quick_benchmark_writes_tidy_csv(loader, tmp_path):
    cfg_path, out = tmp_path / "cfg.yaml", tmp_path / "bench.csv"
    cfg_path.write_text(yaml.safe_dump(small_cfg()))
    devices = ["cpu-1thread", "cpu-default"] + (["mps"] if torch.backends.mps.is_available() else [])
    try:
        bench.main(["--quick", "--config", str(cfg_path), "--out", str(out), "--devices", *devices,
                    "--workers", "1", "2"], env_factory=fake_env_factory)
    finally:
        torch.set_num_threads(bench.DEFAULT_THREADS)

    df = pd.read_csv(out)
    assert list(df.columns) == bench.COLUMNS
    assert df["value"].map(lambda v: math.isfinite(v) and v > 0).all()
    assert {"env_step", "env_reset", "action_select", "update", "update_h2d", "e2e", "parallel"} <= set(df.benchmark)
    for b in ("action_select", "update", "update_h2d", "e2e"):
        assert set(df.loc[df.benchmark == b, "device"]) == set(devices)
    assert set(df.loc[df.benchmark == "parallel", "workers"]) == {1, 2}
