"""Tests for scripts/baseline_table.py (issue #2, point 11).

Offline: `splits._load_raw` is monkeypatched with the synthetic OHLCV of tests/test_envs.py.
"""

import pandas as pd
import pytest
import yaml

from scripts import baseline_table
from src.baselines import BASELINES
from src.metrics import METRIC_KEYS
from tests.test_envs import cfg_for, raw  # noqa: F401  (raw is a fixture)

SEEDS = [0, 1]


@pytest.fixture
def table(raw, tmp_path):
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg_for()))
    out = tmp_path / "out" / "baselines"
    baseline_table.main(["--config", str(config), "--seeds", *map(str, SEEDS), "--out", str(out)])
    return out


def test_files_and_columns(table):
    df = pd.read_csv(table.with_name("baselines.csv"))
    assert list(df.columns) == ["split", "baseline", "seed", "feature_set", *METRIC_KEYS]
    assert len(df) == 2 * len(BASELINES) * len(SEEDS)
    assert set(df["split"]) == {"train", "val"}  # never eval
    assert set(df.loc[df["baseline"] == "ma_crossover", "feature_set"]) == {"technical"}
    assert set(df.loc[df["baseline"] != "ma_crossover", "feature_set"]) == {"default"}
    md = table.with_name("baselines.md").read_text()
    assert md.count("\n| train |") == len(BASELINES) and md.count("\n| val |") == len(BASELINES)


def test_market_equal_across_baselines_and_flat_never_trades(table):
    df = pd.read_csv(table.with_name("baselines.csv"))
    assert df.groupby("split")["market_return"].nunique().eq(1).all()
    flat = df[df["baseline"] == "always_flat"]
    val, train = flat[flat["split"] == "val"], flat[flat["split"] == "train"]
    # val starts flat: no trade, no fee
    assert (val["n_trades"] == 0).all() and (val["portfolio_return"] == 0).all()
    assert (val["excess_return"] == -val["market_return"]).all()
    # train starts at a random position: at most the one trade back to flat at the first step
    assert (train["n_trades"] <= 1).all() and (train["time_in_market"] == 0).all()
