"""Tests for src/final.py (final-agent training) and src/run_eval.py (the single final evaluation).

SYNTHETIC DATA ONLY: splits._load_raw is monkeypatched with tests.test_stubs.synthetic_ohlcv (a fake
hourly history 2025-08-01 .. 2026-10-01 that covers the eval period), the Binance downloaders are
replaced by functions that raise and DATA_DIR points to a temp dir, so no test can hit the network
or read the real data cache. The git checks (src.run_eval.tree_state, also used by src.final) are
monkeypatched where the repo state would otherwise decide the outcome, and time.sleep (render=True
sleeps 1 s per episode) is patched out.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import time

import numpy as np
import pandas as pd
import pytest
import yaml

from src import data as data_mod, envs, features, final, run_eval, splits
from src.agents.ensemble import EnsembleAgent, MeanQEnsembleAgent, VoteEnsembleAgent
from src.notebook_eval import evaluate_agent
from src.splits import EVAL_END, EVAL_START
from src.utils import set_seed
from tests.test_stubs import ROOT, FakeLoader, small_cfg, synthetic_ohlcv, ts

FINAL_START = ts("2025-08-17")
SEEDS = [0, 1, 2]
STEPS = 300


def _clean_tree(root=None):
    return "c" * 40, False


def _dirty_tree(root=None):
    return "d" * 40, True


def _no_network(*a, **k):
    raise AssertionError("a test tried to download data")


def _offline(mp, tmp_dir):
    """Monkeypatch everything that could reach real data; returns the FakeLoader."""
    splits._build_splits.cache_clear()
    final._cached_frame.cache_clear()
    fake = FakeLoader(synthetic_ohlcv())
    mp.setattr(splits, "_load_raw", fake)
    mp.setattr(splits, "_download", _no_network)
    mp.setattr(data_mod, "_download", _no_network)
    mp.setattr(splits, "DATA_DIR", tmp_dir / "no_data")
    mp.setattr(data_mod, "DATA_DIR", tmp_dir / "no_data")
    return fake


@pytest.fixture
def loader(monkeypatch, tmp_path):
    fake = _offline(monkeypatch, tmp_path)
    yield fake
    splits._build_splits.cache_clear()
    final._cached_frame.cache_clear()


def final_cfg(name="tiny_final", feature_set="default"):
    cfg = small_cfg(feature_set=feature_set)
    cfg.update(name=name, parent=None, change="final test", group="baseline", seeds=SEEDS)
    cfg["agent"] = {"algo": "dqn", "double": False, "dueling": True, "n_step": 1, "hidden": [16, 16],
                    "lr": 1e-3, "gamma": 0.99, "batch_size": 16, "learning_starts": 50, "train_freq": 2,
                    "target_update": 100, "eps_decay_steps": 200}
    cfg["train"] = {"total_steps": 100_000, "eval_every": 10_000, "device": "cpu", "log_every": 100}
    return cfg


# --- the train-only frame ---------------------------------------------------------------------

@pytest.mark.parametrize("feature_set", sorted(features.FEATURE_SETS))
@pytest.mark.parametrize("normalize, clip", [(True, None), (False, None), (True, 5.0), (True, 0.5), (True, 1)])
def test_train_frame_equals_get_splits_train(loader, feature_set, normalize, clip):
    cfg = small_cfg(feature_set=feature_set, normalize=normalize, clip=clip)
    ref = splits.get_splits(cfg)["train"]
    got = final.build_train_frame(cfg["data"], cfg["data"]["train_start"], cfg["data"]["val_start"])
    pd.testing.assert_frame_equal(got, ref, check_exact=True)
    assert got.index.equals(ref.index)
    assert got.attrs == ref.attrs  # norm_stats (if normalize) and filled_hours, exactly
    if normalize:
        assert got.attrs["norm_stats"] == ref.attrs["norm_stats"]
    if clip is not None:
        names = features.feature_columns(feature_set)
        unclipped = final.build_train_frame({**cfg["data"], "clip": None}, cfg["data"]["train_start"],
                                            cfg["data"]["val_start"])
        assert got.attrs["norm_stats"] == unclipped.attrs["norm_stats"]  # stats of the unclipped rows
        assert got[names].abs().to_numpy().max() <= clip
        pd.testing.assert_frame_equal(got[names], unclipped[names].clip(-clip, clip), check_exact=True)
        other = [c for c in got.columns if c not in names]
        pd.testing.assert_frame_equal(got[other], unclipped[other], check_exact=True)
        if clip == 0.5:  # the small clip must actually bite on every feature set
            assert (unclipped[names].abs() > clip).to_numpy().any()


def test_train_frame_equals_get_splits_train_long_window(loader):
    # a long window, ending on the last day get_splits allows (val_end = EVAL_START)
    cfg = small_cfg(train_start="2025-08-17", val_start="2026-08-10", val_end="2026-08-17")
    ref = splits.get_splits(cfg)["train"]
    got = final.build_train_frame(cfg["data"], "2025-08-17", "2026-08-10")
    pd.testing.assert_frame_equal(got, ref, check_exact=True)
    assert got.attrs == ref.attrs


def test_make_train_env_matches_make_env(loader):
    cfg = final_cfg()
    frame = splits.get_splits(cfg)["train"]
    a, b = final.make_train_env(cfg, frame).unwrapped, envs.make_env(cfg, "train").unwrapped
    pd.testing.assert_frame_equal(a.df, b.df, check_exact=True)
    for attr in ("positions", "trading_fees", "borrow_interest_rate", "reward_function", "windows",
                 "max_episode_duration", "initial_position", "name"):
        assert getattr(a, attr) == getattr(b, attr), attr
    actions = np.random.default_rng(0).integers(0, len(cfg["env"]["positions"]), 50)
    traces = []
    for env in (a, b):
        set_seed(3)
        obs, _ = env.reset(seed=3)
        trace = [obs]
        for act in actions:
            obs, r, *_ = env.step(int(act))
            trace += [obs, r]
        traces.append(trace)
    for x, y in zip(*traces):
        np.testing.assert_array_equal(x, y)


def test_final_train_frame_is_the_year_before_eval_and_never_reaches_it(loader, tmp_path):
    cfg = final.resolve_final_config(final_cfg(), 0, tmp_path / "seed0")
    frame = final.final_train_frame(cfg)
    assert frame.index.min() == FINAL_START
    assert frame.index.max() == EVAL_START - pd.Timedelta(hours=1)
    assert frame.index.equals(pd.date_range(FINAL_START, EVAL_START, freq="h", inclusive="left"))
    assert loader.calls and all(end <= EVAL_START for _, end in loader.calls)
    env = final.make_train_env(cfg, frame)
    final.check_train_env(env, FINAL_START, EVAL_START)
    assert env.unwrapped.df.index.max() < EVAL_START.tz_localize(None)


def test_leaky_loader_is_caught(monkeypatch, tmp_path):
    _offline(monkeypatch, tmp_path)
    full = synthetic_ohlcv()
    monkeypatch.setattr(splits, "_load_raw", lambda start, end: full.loc[full.index >= start].copy())
    with pytest.raises(AssertionError, match="at or after the train end"):
        final.build_train_frame(small_cfg()["data"], FINAL_START, EVAL_START)
    with pytest.raises(ValueError, match="after EVAL_START"):
        final.build_train_frame(small_cfg()["data"], FINAL_START, EVAL_START + pd.Timedelta(hours=1))


BAD_CLIPS = [0, -1, "5", True, float("nan"), float("inf"), -float("inf")]


@pytest.mark.parametrize("data", [{"clip": c} for c in BAD_CLIPS] + [{"clip": 5.0, "normalize": False}])
def test_invalid_clip_raises_before_loading(loader, tmp_path, monkeypatch, data):
    monkeypatch.setattr(final, "tree_state", _clean_tree)
    cfg = final_cfg()
    cfg["data"].update(data)
    match = "normalize" if data.get("normalize") is False else "clip"
    with pytest.raises(ValueError, match=match):
        final.build_train_frame(cfg["data"], FINAL_START, EVAL_START)
    with pytest.raises(ValueError, match=match):
        final.resolve_final_config(cfg, 0, tmp_path / "seed0")
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=match):
        final.main(["--config", str(path), "--seeds", "0", "--out", str(tmp_path / "out"), "--allow-dirty"])
    assert not loader.calls and not (tmp_path / "out").exists()


def test_clip_null_is_no_clipping(loader):
    a = final.build_train_frame(small_cfg(clip=None)["data"], FINAL_START, EVAL_START)
    b = final.build_train_frame(small_cfg()["data"], FINAL_START, EVAL_START)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert a.attrs == b.attrs


def test_resolved_config_dates(tmp_path):
    cfg = final.resolve_final_config(final_cfg(), 2, tmp_path / "seed2")
    assert cfg["final"]["train_start"] == "2025-08-17" and cfg["final"]["train_end"] == "2026-08-17"
    assert cfg["data"]["train_start"] == "2025-08-17"
    assert (cfg["data"]["val_start"], cfg["data"]["val_end"]) == ("2026-08-16", "2026-08-17")
    assert "eval_every" not in cfg["train"] and "select_metric" not in cfg["train"]
    assert cfg["seed"] == 2 and cfg["data"]["normalizer_path"] == str((tmp_path / "seed2" / "normalizer.json").resolve())
    two = final.resolve_final_config({**final_cfg(), "data": {**final_cfg()["data"], "train_years": 2}}, 0, tmp_path)
    assert two["final"]["train_start"] == "2024-08-17"


# --- the eval frame does not depend on the nominal val dates ---------------------------------

@pytest.mark.parametrize("feature_set", ["default", "technical"])
def test_eval_frame_independent_of_nominal_val_dates(loader, tmp_path, feature_set):
    cfg = final.resolve_final_config(final_cfg(feature_set=feature_set), 0, tmp_path / "seed0")
    splits.save_norm_stats(final.final_train_frame(cfg).attrs["norm_stats"], tmp_path / "seed0" / "normalizer.json")
    frames = []
    for val_start in ("2026-08-16", "2026-06-17", "2026-01-01"):
        splits._build_splits.cache_clear()
        c = {**cfg, "data": {**cfg["data"], "val_start": val_start}}
        frames.append(envs.make_env(c, "eval").unwrapped.df)
    for f in frames[1:]:
        pd.testing.assert_frame_equal(f, frames[0], check_exact=True)
    idx = frames[0].index
    assert idx.min() == EVAL_START.tz_localize(None) and idx.max() == (EVAL_END - pd.Timedelta(hours=1)).tz_localize(None)

    # and they equal the features built from only the warm-up before EVAL_START (exact for default; the
    # technical set's EWMs depend on their first row by < 1e-10, see src/features.py)
    names = features.feature_columns(feature_set)
    warmup = max(splits.WARMUP, pd.Timedelta(hours=features.warmup_hours(feature_set)))
    raw = loader.frame.loc[(loader.frame.index >= EVAL_START - warmup) & (loader.frame.index < EVAL_END)]
    direct = features.build_features(raw, feature_set).loc[EVAL_START:]
    stats = splits.load_norm_stats(tmp_path / "seed0" / "normalizer.json")
    z = (direct[names] - pd.Series(stats["mean"])[names]) / pd.Series(stats["std"])[names]
    got = frames[0][names].to_numpy()
    if feature_set == "default":
        np.testing.assert_array_equal(got, z.to_numpy())
    else:
        np.testing.assert_allclose(got, z.to_numpy(), rtol=0, atol=1e-8)


# --- end to end: final training -> single final evaluation -----------------------------------

@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("final_e2e")
    with pytest.MonkeyPatch.context() as mp:
        fake = _offline(mp, tmp)
        mp.setattr(final, "tree_state", _clean_tree)
        cfg_path = tmp / "tiny_final.yaml"
        cfg_path.write_text(yaml.safe_dump(final_cfg()))
        out = tmp / "runs_final"
        rc = final.main(["--config", str(cfg_path), "--seeds", *map(str, SEEDS), "--out", str(out),
                         "--total-steps", str(STEPS), "--quiet"])
        train_calls = list(fake.calls)
        yield {"tmp": tmp, "cfg_path": cfg_path, "out": out, "rc": rc, "loader": fake,
               "train_calls": train_calls, "mp": mp}
    splits._build_splits.cache_clear()
    final._cached_frame.cache_clear()


def test_final_runs_written(e2e):
    assert e2e["rc"] == 0
    assert e2e["train_calls"] and all(end <= EVAL_START for _, end in e2e["train_calls"])
    norms = []
    for s in SEEDS:
        d = e2e["out"] / "tiny_final" / f"seed{s}"
        assert sorted(p.name for p in d.iterdir()) == sorted(
            ["config.yaml", "normalizer.json", "model_final.pt", "train_log.csv", "summary.json"])
        summary = json.loads((d / "summary.json").read_text())
        assert summary["status"] == "ok" and summary["total_steps"] == STEPS and summary["seed"] == s
        assert summary["train_start"] == "2025-08-17" and summary["train_end"] == "2026-08-17"
        assert summary["n_train_candles"] == 365 * 24
        assert summary["final_train_excess_return"] is not None and summary["git_commit"] == "c" * 40
        assert summary["git_dirty"] is False and summary["allow_dirty"] is False
        assert summary["model_final_sha256"] == final.sha256_of(d / "model_final.pt")
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        assert cfg["train"]["total_steps"] == STEPS and cfg["seed"] == s
        assert envs.resolve_normalizer_path(cfg["data"]["normalizer_path"]) == (d / "normalizer.json").resolve()
        assert (cfg["data"]["train_start"], cfg["data"]["val_start"], cfg["data"]["val_end"]) == (
            "2025-08-17", "2026-08-16", "2026-08-17")
        log = pd.read_csv(d / "train_log.csv")
        assert set(log["kind"]) <= {"episode", "train"} and log["step"].max() <= STEPS
        norms.append(splits.load_norm_stats(d / "normalizer.json"))
    assert all(n == norms[0] for n in norms)
    # = the stats fitted on the final train year (the e2e fixture's synthetic loader is still active)
    frame = final.build_train_frame(final_cfg()["data"], FINAL_START, EVAL_START)
    assert frame.attrs["norm_stats"] == norms[0]


def test_final_skips_completed_seeds(e2e, capsys):
    model = e2e["out"] / "tiny_final" / "seed0" / "model_final.pt"
    before = model.stat().st_mtime_ns
    rc = final.main(["--config", str(e2e["cfg_path"]), "--seeds", "0", "--out", str(e2e["out"]),
                     "--total-steps", str(STEPS), "--quiet"])
    assert rc == 0 and "skip" in capsys.readouterr().out and model.stat().st_mtime_ns == before


def _eval_args(e2e, out, mode="vote", *extra):
    return ["--config", str(e2e["out"] / "tiny_final"), "--seeds", *map(str, SEEDS), "--mode", mode,
            "--out", str(out), *extra]


def test_run_eval_refuses_without_flag(e2e, monkeypatch, capsys):
    calls = len(e2e["loader"].calls)
    monkeypatch.setattr(final, "load_final_ensemble", _no_network)
    monkeypatch.setattr(run_eval, "tree_state", _no_network)
    out = e2e["tmp"] / "eval_noflag"
    assert run_eval.main(_eval_args(e2e, out)) == run_eval.EXIT_NOT_SURE
    assert "--i-am-sure-this-is-final" in capsys.readouterr().err
    assert len(e2e["loader"].calls) == calls and not out.exists()


def test_run_eval_refuses_dirty_tree(e2e, monkeypatch):
    calls = len(e2e["loader"].calls)
    monkeypatch.setattr(run_eval, "tree_state", _dirty_tree)
    monkeypatch.setattr(final, "load_final_ensemble", _no_network)
    out = e2e["tmp"] / "eval_dirty"
    assert run_eval.main(_eval_args(e2e, out, "vote", "--i-am-sure-this-is-final")) == run_eval.EXIT_DIRTY
    monkeypatch.setattr(run_eval, "tree_state", lambda root=None: (None, None))
    assert run_eval.main(_eval_args(e2e, out, "vote", "--i-am-sure-this-is-final")) == run_eval.EXIT_DIRTY
    assert len(e2e["loader"].calls) == calls and not out.exists()


@pytest.mark.parametrize("mode", ["vote", "mean_q"])
def test_run_eval_end_to_end(e2e, monkeypatch, mode):
    monkeypatch.setattr(run_eval, "tree_state", _clean_tree)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    out = e2e["tmp"] / f"eval_{mode}"
    assert run_eval.main(_eval_args(e2e, out, mode, "--i-am-sure-this-is-final")) == 0
    assert list((out / "render_logs").glob("BTCUSD_*.pkl"))  # render=True, as in the notebook
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["evaluation_results.csv", "baseline_buy_and_hold.csv", "baseline_always_flat.csv", "eval_log.json",
         "render_logs"])

    df = pd.read_csv(out / "evaluation_results.csv")
    assert list(df.columns) == run_eval.CSV_COLUMNS and len(df) == 10
    assert df["episode"].tolist() == list(range(1, 11))
    assert (df["steps"] == 31 * 24 - 1).all()
    bh, flat = pd.read_csv(out / "baseline_buy_and_hold.csv"), pd.read_csv(out / "baseline_always_flat.csv")
    for b in (bh, flat):
        assert list(b.columns) == run_eval.CSV_COLUMNS and len(b) == 10
    # same market every episode; always flat earns ~0 (up to fees on the first trade)
    assert np.allclose(df["market_return"], bh["market_return"]) and np.allclose(df["market_return"], flat["market_return"])
    assert (flat["portfolio_return"].abs() < 1e-3).all()
    assert (bh["excess_return"].abs() < 1e-2).all()

    log = json.loads((out / "eval_log.json").read_text())
    assert log["status"] == "complete" and log["warnings"] == [] and log["removed_previous_outputs"] == []
    assert len(log["eval_period"]["frame_sha256"]) == 64
    assert log["git_commit"] == "c" * 40 and log["git_dirty"] is False
    assert log["mode"] == mode and log["seeds"] == SEEDS and log["num_episodes"] == 10 and log["env_seed"] == 0
    assert log["config_name"] == "tiny_final" and log["config"]["final"]["train_end"] == "2026-08-17"
    assert log["normalizer_sha256"] == final.sha256_of(e2e["out"] / "tiny_final" / "seed0" / "normalizer.json")
    assert [m["sha256"] for m in log["members"]] == [
        final.sha256_of(e2e["out"] / "tiny_final" / f"seed{s}" / "model_final.pt") for s in SEEDS]
    assert log["eval_period"]["n_candles"] == 31 * 24
    assert np.isclose(log["results"]["agent"]["mean_excess_return"], df["excess_return"].mean())
    assert set(log["results"]) == {"agent", "buy_and_hold", "always_flat"} and "src.run_eval" in log["command"]

    # the CSV is what evaluate_agent gives for the loaded ensemble on the same env and RNG seed
    agent, cfg = final.load_final_ensemble(e2e["out"], "tiny_final", SEEDS, mode)
    assert isinstance(agent, VoteEnsembleAgent if mode == "vote" else MeanQEnsembleAgent)
    set_seed(0)
    again = evaluate_agent(agent, envs.make_env(cfg, "eval"), num_episodes=10, csv_path=e2e["tmp"] / "again.csv")
    pd.testing.assert_frame_equal(again, df, check_dtype=False)

    # a second run is refused; --overwrite-existing-eval deletes the old outputs first, then reruns
    assert run_eval.main(_eval_args(e2e, out, mode, "--i-am-sure-this-is-final")) == run_eval.EXIT_EXISTS
    stale = out / "render_logs" / "stale.pkl"
    stale.write_text("old")
    assert run_eval.main(_eval_args(e2e, out, mode, "--i-am-sure-this-is-final", "--overwrite-existing-eval")) == 0
    assert not stale.exists()
    log2 = json.loads((out / "eval_log.json").read_text())
    assert log2["status"] == "complete" and str(out / "render_logs") in log2["removed_previous_outputs"]
    assert log2["eval_period"]["frame_sha256"] == log["eval_period"]["frame_sha256"]
    pd.testing.assert_frame_equal(pd.read_csv(out / "evaluation_results.csv"), df)


def test_run_eval_logs_started_before_evaluating(e2e, monkeypatch):
    monkeypatch.setattr(run_eval, "tree_state", _clean_tree)
    out = e2e["tmp"] / "eval_crash"
    seen = {}

    def crash(*a, **k):
        seen.update(json.loads((out / "eval_log.json").read_text()))
        raise RuntimeError("boom")

    monkeypatch.setattr("src.notebook_eval.evaluate_agent", crash)
    with pytest.raises(RuntimeError, match="boom"):
        run_eval.main(_eval_args(e2e, out, "vote", "--i-am-sure-this-is-final"))
    assert seen["status"] == "started" and seen["git_commit"] == "c" * 40 and seen["seeds"] == SEEDS
    assert seen["mode"] == "vote" and len(seen["members"]) == 3 and seen["normalizer_sha256"]
    assert json.loads((out / "eval_log.json").read_text())["status"] == "started"
    assert run_eval.main(_eval_args(e2e, out, "vote", "--i-am-sure-this-is-final")) == run_eval.EXIT_EXISTS


def test_run_eval_warns_on_seed_subset(e2e, monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "tree_state", _clean_tree)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    out = e2e["tmp"] / "eval_subset"
    args = ["--config", str(e2e["out"] / "tiny_final"), "--seeds", "0", "1", "--mode", "mean_q", "--out", str(out),
            "--num-episodes", "2", "--i-am-sure-this-is-final"]
    assert run_eval.main(args) == 0
    assert "differ from the seeds present" in capsys.readouterr().err
    log = json.loads((out / "eval_log.json").read_text())
    assert len(log["warnings"]) == 1 and log["seeds"] == [0, 1]
    assert run_eval.seeds_warning(e2e["out"], "tiny_final", SEEDS) is None


def test_load_final_ensemble_checks_members(e2e, tmp_path):
    import shutil
    root = tmp_path / "copy"
    shutil.copytree(e2e["out"], root)
    # the copied configs still point to the original run's normalizer.json (absolute: outside the repo)
    with pytest.raises(ValueError, match="not this run's normalizer.json"):
        final.load_final_ensemble(root, "tiny_final", SEEDS, "vote")
    for s in SEEDS:
        d = root / "tiny_final" / f"seed{s}"
        c = yaml.safe_load((d / "config.yaml").read_text())
        c["data"]["normalizer_path"] = str(d / "normalizer.json")
        (d / "config.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    agent, cfg = final.load_final_ensemble(root, "tiny_final", SEEDS, "vote")
    assert len(agent.agents) == 3 and agent.mode == "vote" and "final" in cfg
    with pytest.raises(ValueError, match="mode"):
        final.load_final_ensemble(root, "tiny_final", SEEDS, "max")
    with pytest.raises(ValueError, match="duplicate"):
        final.load_final_ensemble(root, "tiny_final", [0, 0], "vote")
    with pytest.raises(ValueError, match="status"):
        final.load_final_ensemble(root, "tiny_final", [0, 7], "vote")

    d1 = root / "tiny_final" / "seed1"
    cfg1 = yaml.safe_load((d1 / "config.yaml").read_text())
    (d1 / "config.yaml").write_text(yaml.safe_dump({**cfg1, "agent": {**cfg1["agent"], "gamma": 0.5}}))
    with pytest.raises(ValueError, match="differs"):
        final.load_final_ensemble(root, "tiny_final", SEEDS, "vote")
    (d1 / "config.yaml").write_text(yaml.safe_dump(cfg1))
    stats = splits.load_norm_stats(d1 / "normalizer.json")
    stats["mean"]["feature_close"] += 1e-9
    splits.save_norm_stats(stats, d1 / "normalizer.json")
    with pytest.raises(ValueError, match="normalizer"):
        final.load_final_ensemble(root, "tiny_final", SEEDS, "vote")
    with pytest.raises(ValueError, match="differs"):
        final.check_shared_normalizer(root / "tiny_final")


def test_final_refuses_dirty_tree_unless_allowed(loader, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(final, "tree_state", _dirty_tree)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(final_cfg()))
    out = tmp_path / "o"
    args = ["--config", str(path), "--seeds", "0", "--out", str(out), "--total-steps", "60", "--quiet"]
    assert final.main(args) == 4
    assert "dirty" in capsys.readouterr().err and not loader.calls and not out.exists()
    monkeypatch.setattr(final, "tree_state", lambda root=None: (None, None))
    assert final.main(args) == 4

    monkeypatch.setattr(final, "tree_state", _dirty_tree)
    assert final.main(args + ["--allow-dirty"]) == 0
    summary = json.loads((out / "tiny_final" / "seed0" / "summary.json").read_text())
    assert summary["status"] == "ok" and summary["git_dirty"] is True and summary["allow_dirty"] is True
    with pytest.raises(ValueError, match="dirty"):  # run_eval's loader refuses it
        final.load_final_ensemble(out, "tiny_final", [0], "vote")


def test_workers_launch_one_subprocess_per_seed(loader, tmp_path, monkeypatch):
    monkeypatch.setattr(final, "tree_state", _clean_tree)
    cmds = []

    def launch(cmd):
        assert loader.calls, "the parent builds (and caches) the train frame before launching workers"
        cmds.append(cmd)
        return 0

    monkeypatch.setattr(final, "_run_subprocess", launch)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(final_cfg()))
    assert final.main(["--config", str(path), "--seeds", "3", "4", "--out", str(tmp_path / "o"),
                       "--workers", "2", "--total-steps", "50", "--allow-dirty"]) == 0
    assert sorted(c[c.index("--seeds") + 1] for c in cmds) == ["3", "4"]
    assert all(c[1:3] == ["-m", "src.final"] and "--total-steps" in c and "--workers" in c
               and "--allow-dirty" in c for c in cmds)
    assert all(end <= EVAL_START for _, end in loader.calls)


# --- data.clip end to end: final training -> run_eval ------------------------------------------

CLIP = 0.5  # small, so it bites on the synthetic features (train and eval)
CLIP_SEEDS = [0, 1]


def test_final_training_and_run_eval_with_clip(loader, tmp_path, monkeypatch):
    monkeypatch.setattr(final, "tree_state", _clean_tree)
    monkeypatch.setattr(run_eval, "tree_state", _clean_tree)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    names = features.feature_columns("default")
    train_dfs, eval_dfs = [], []
    real_train_env, real_make_env = final.make_train_env, envs.make_env

    def spy_train_env(cfg, frame, full_length=False):
        env = real_train_env(cfg, frame, full_length)
        train_dfs.append(env.unwrapped.df)
        return env

    def spy_make_env(cfg, split):
        env = real_make_env(cfg, split)
        if split == "eval":
            eval_dfs.append((cfg, env.unwrapped.df))
        return env

    monkeypatch.setattr(final, "make_train_env", spy_train_env)
    monkeypatch.setattr(envs, "make_env", spy_make_env)  # run_eval imports it from src.envs at call time

    cfg = final_cfg(name="tiny_clip")
    cfg["data"]["clip"] = CLIP
    path = tmp_path / "tiny_clip.yaml"
    path.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "runs_final"
    assert final.main(["--config", str(path), "--seeds", *map(str, CLIP_SEEDS), "--out", str(out),
                       "--total-steps", "80", "--quiet"]) == 0

    # training: every train env (training + the full-length train metrics episode) saw clipped features
    assert len(train_dfs) == 2 * len(CLIP_SEEDS)
    unclipped = final.build_train_frame(final_cfg()["data"], FINAL_START, EVAL_START)
    for df in train_dfs:
        assert df[names].abs().to_numpy().max() <= CLIP
        np.testing.assert_array_equal(df[names].to_numpy(), unclipped[names].clip(-CLIP, CLIP).to_numpy())
    assert (unclipped[names].abs() > CLIP).to_numpy().any()
    for s in CLIP_SEEDS:
        d = out / "tiny_clip" / f"seed{s}"
        saved = yaml.safe_load((d / "config.yaml").read_text())
        assert saved["data"]["clip"] == CLIP  # kept, so make_env(cfg, "eval") clips identically
        # normalizer.json: the stats of the UNCLIPPED final train year, the same as without clip
        assert splits.load_norm_stats(d / "normalizer.json") == unclipped.attrs["norm_stats"]
    assert all(end <= EVAL_START for _, end in loader.calls)

    # the single final evaluation (vote): its eval env is clipped too
    ev = tmp_path / "eval_clip"
    assert run_eval.main(["--config", str(out / "tiny_clip"), "--seeds", *map(str, CLIP_SEEDS), "--mode", "vote",
                          "--out", str(ev), "--num-episodes", "2", "--i-am-sure-this-is-final"]) == 0
    assert len(eval_dfs) == 1
    ecfg, edf = eval_dfs[0]
    assert ecfg["data"]["clip"] == CLIP
    assert edf[names].abs().to_numpy().max() <= CLIP
    stats = splits.load_norm_stats(out / "tiny_clip" / "seed0" / "normalizer.json")
    warmup = max(splits.WARMUP, pd.Timedelta(hours=features.warmup_hours("default")))
    raw = loader.frame.loc[(loader.frame.index >= EVAL_START - warmup) & (loader.frame.index < EVAL_END)]
    z = (features.build_features(raw, "default").loc[EVAL_START:][names] - pd.Series(stats["mean"])[names]) \
        / pd.Series(stats["std"])[names]
    assert (z.abs() > CLIP).to_numpy().any()  # the clip bites on the eval frame
    np.testing.assert_array_equal(edf[names].to_numpy(), z.clip(-CLIP, CLIP).to_numpy())
    log = json.loads((ev / "eval_log.json").read_text())
    assert log["status"] == "complete" and log["config"]["data"]["clip"] == CLIP
    assert log["eval_period"]["frame_sha256"] == run_eval.frame_sha256(edf)


# --- run_eval helpers --------------------------------------------------------------------------

def test_baseline_agents_use_position_indexes():
    from src.baselines import AlwaysFlat, BuyAndHold
    b = run_eval.baseline_agents({"env": {"positions": [-1, 0, 0.5, 1, 2]}})
    assert isinstance(b["buy_and_hold"], BuyAndHold) and isinstance(b["always_flat"], AlwaysFlat)
    assert b["buy_and_hold"].choose_action_eval(None) == 3 and b["always_flat"].choose_action_eval(None) == 1
    b = run_eval.baseline_agents({"env": {"positions": [0.0, 1.0]}})
    assert b["buy_and_hold"].choose_action_eval(None) == 1 and b["always_flat"].choose_action_eval(None) == 0
    with pytest.raises(ValueError):
        run_eval.baseline_agents({"env": {"positions": [0, 0.5]}})


def test_resolve_paths_against_repo_root(tmp_path, monkeypatch):
    (tmp_path / "x").mkdir()
    assert run_eval.resolve_config_arg(str(tmp_path / "x"), "runs/final") == (tmp_path, "x")
    monkeypatch.chdir(tmp_path)  # the CWD must not matter
    assert run_eval.resolve_config_arg("configs/dqn_dueling.yaml", "runs/final") == (
        ROOT / "runs" / "final", "dqn_dueling")
    assert run_eval.resolve_config_arg("dqn_dueling", "r") == (ROOT / "r", "dqn_dueling")
    assert run_eval.resolve_config_arg("x", "runs/final") == (ROOT / "runs" / "final", "x")  # not ./x
    assert run_eval.resolve_repo_path("eval") == ROOT / "eval" == final.resolve_repo_path("eval")
    assert final.resolve_repo_path(tmp_path) == tmp_path


def test_tree_state_ignores_runs_and_eval(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, timeout=30)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    git("add", "-A")
    git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "init")
    assert run_eval.tree_state(tmp_path)[1] is False
    for p in ("runs/r/seed0/summary.json", "eval/evaluation_results.csv"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x\n")
    assert run_eval.tree_state(tmp_path)[1] is False
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert run_eval.tree_state(tmp_path)[1] is True


def test_fixed_mode_ensembles():
    class Q:
        obs_dim, n_actions = 1, 3

        def __init__(self, q):
            self.q = np.array(q)

        def q_values(self, s):
            return self.q

    m = [Q([1.0, 0, 0]), Q([0, 0.1, 0]), Q([0, 0.1, 0])]
    assert VoteEnsembleAgent(m).choose_action_eval(None) == EnsembleAgent(m, "vote").choose_action_eval(None) == 1
    assert MeanQEnsembleAgent(m).choose_action_eval(None) == EnsembleAgent(m, "mean_q").choose_action_eval(None) == 0
    with pytest.raises(ValueError):
        VoteEnsembleAgent(m, mode="mean_q")


def test_src_notebook_evaluate_agent_is_verbatim():
    nb = json.loads((ROOT / "Project_Instruction_New_Class.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell = next(c for c in cells if c.startswith("def evaluate_agent"))
    assert inspect.getsource(evaluate_agent).rstrip("\n") == cell.rstrip("\n")
    from tests.notebook_eval import evaluate_agent as reexported
    assert reexported is evaluate_agent
