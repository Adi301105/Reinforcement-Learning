"""Baseline table on train and val (issue #2, point 11). Eval is never touched.

    python -m scripts.baseline_table [--config configs/dqn_baseline.yaml] [--seeds 0 1 2 3 4]
                                     [--out results/baselines_trainval]

For each split (train, val), each baseline in BASELINES and each seed: one greedy episode with
run_episode, metrics with compute_metrics. ma_crossover runs on the same cfg with
data.feature_set = technical, de-normalised with the train-fitted stats of that feature set.
The train env starts at a random position drawn from the global numpy RNG, so it is seeded per
run (np.random.seed(seed) and env.reset(seed=seed)); val starts flat, so deterministic baselines
give identical runs on every seed (kept for a uniform table).

Writes <out>.csv (one row per split x baseline x seed) and <out>.md (mean ± std over seeds).
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines import BASELINES, make_baseline
from src.envs import make_env
from src.metrics import METRIC_KEYS, compute_metrics, run_episode
from src.splits import get_splits, save_norm_stats

SPLITS = ("train", "val")  # never "eval"
CSV_COLUMNS = ["split", "baseline", "seed", "feature_set", *METRIC_KEYS]
# (csv column, md header, scale, unit, signed)
TABLE_COLUMNS = [
    ("portfolio_return", "Portfolio", 100, "%", True),
    ("market_return", "Market", 100, "%", True),
    ("excess_return", "Excess", 100, "%", True),
    ("sharpe", "Sharpe", 1, "", True),
    ("max_drawdown", "Max DD", 100, "%", False),
    ("n_trades", "Trades", 1, "", False),
    ("time_in_market", "Time in market", 100, "%", False),
]


def technical_cfg(cfg, tmp_dir) -> dict:
    """cfg with data.feature_set = technical and, if normalize, normalizer_path -> train-fitted stats."""
    tcfg = copy.deepcopy(cfg)
    tcfg["data"]["feature_set"] = "technical"
    if tcfg["data"].get("normalize", False):
        path = Path(tmp_dir) / "normalizer_technical.json"
        save_norm_stats(get_splits(tcfg)["train"].attrs["norm_stats"], path)
        tcfg["data"]["normalizer_path"] = str(path)
    return tcfg


def run_one(name, cfg, split, seed) -> dict:
    agent = make_baseline(name, cfg, **({"seed": seed} if name == "random" else {}))
    env = make_env(cfg, split)
    np.random.seed(seed)  # train: the initial position is drawn from the global RNG at reset
    metrics = compute_metrics(run_episode(agent, env, seed=seed))
    env.close()
    return metrics


def build_rows(cfg, seeds, tmp_dir) -> pd.DataFrame:
    tcfg = technical_cfg(cfg, tmp_dir)
    rows = []
    for split in SPLITS:
        for name in BASELINES:
            run_cfg = tcfg if name == "ma_crossover" else cfg
            for seed in seeds:
                m = run_one(name, run_cfg, split, seed)
                rows.append({"split": split, "baseline": name, "seed": int(seed),
                             "feature_set": run_cfg["data"].get("feature_set", "default"),
                             **{k: m[k] for k in METRIC_KEYS},
                             "action_dist": json.dumps(m["action_dist"], sort_keys=True)})
    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    for split, part in df.groupby("split"):
        market = part["market_return"].to_numpy()
        assert np.all(market == market[0]), f"{split}: market return differs across baselines: {set(market)}"
    return df


def _cell(values: pd.Series, scale, unit, signed) -> str:
    mean = values.mean() * scale
    std = (values.std(ddof=1) if len(values) > 1 else 0.0) * scale
    digits = 1 if values.name == "n_trades" or unit == "%" else 2
    sign = "+" if signed else ""
    return f"{mean:{sign}.{digits}f}{unit} ± {std:.{digits}f}{unit}"


def to_markdown(df: pd.DataFrame, seeds) -> str:
    lines = [f"Baselines on train and val: mean ± std over seeds {list(seeds)} (sample std; 0 for "
             "deterministic runs). Excess = portfolio - market. Eval not used.", "",
             "| Split | Baseline | Features | " + " | ".join(c[1] for c in TABLE_COLUMNS) + " |",
             "|---|---|---|" + "---|" * len(TABLE_COLUMNS)]
    for split in SPLITS:
        for name in BASELINES:
            part = df[(df["split"] == split) & (df["baseline"] == name)]
            cells = [_cell(part[col], scale, unit, signed) for col, _, scale, unit, signed in TABLE_COLUMNS]
            lines.append(f"| {split} | {name} | {part['feature_set'].iloc[0]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description="Baseline table on train and val (never eval).")
    parser.add_argument("--config", default="configs/dqn_baseline.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", default="results/baselines_trainval")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    with tempfile.TemporaryDirectory() as tmp:
        df = build_rows(cfg, args.seeds, tmp)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_name(out.name + ".csv"), index=False)
    md = to_markdown(df, args.seeds)
    out.with_name(out.name + ".md").write_text(md)
    print(md)
    return df


if __name__ == "__main__":
    main()
