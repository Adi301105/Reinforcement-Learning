"""Tests for src/train.py (issue #1): run directory, best-on-val selection, statuses, no eval leakage.

Offline and fast: splits._load_raw is monkeypatched with synthetic hourly OHLCV (tests/test_stubs.py)
and the runs are tiny (a few hundred env steps).
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import envs, splits, train
from src.agents.dqn import DQNAgent
from src.metrics import compute_metrics, run_episode
from src.splits import EVAL_START
from tests.notebook_eval import evaluate_agent
from tests.test_stubs import ROOT, FakeLoader, small_cfg, synthetic_ohlcv, ts

TOTAL_STEPS, EVAL_EVERY = 700, 200
METRICS = train.SCALAR_METRICS + ("action_dist",)


@pytest.fixture
def loader(monkeypatch):
    splits._build_splits.cache_clear()
    fake = FakeLoader(synthetic_ohlcv())
    monkeypatch.setattr(splits, "_load_raw", fake)
    yield fake
    splits._build_splits.cache_clear()


def train_cfg(**train_overrides):
    cfg = small_cfg()
    cfg.update(name="tiny_dqn", parent=None, change="baseline", group="baseline", seeds=[0, 1, 2])
    cfg["agent"] = {"algo": "dqn", "double": False, "dueling": False, "n_step": 1, "hidden": [32, 32],
                    "lr": 1e-3, "gamma": 0.99, "batch_size": 32, "learning_starts": 50, "train_freq": 2,
                    "target_update": 100, "eps_decay_steps": 300}
    cfg["train"] = {"total_steps": TOTAL_STEPS, "eval_every": EVAL_EVERY, "device": "cpu", "log_every": 100,
                    **train_overrides}
    return cfg


def do_run(tmp_path, cfg=None, seed=0, **kw):
    return train.run(cfg or train_cfg(), seed, out=tmp_path / "runs", verbose=False, **kw)


def eval_rows(run_dir):
    log = pd.read_csv(run_dir / "train_log.csv")
    return log[log["kind"].isin(["eval", "final_eval"])]


# --- run directory -----------------------------------------------------------------------------

def test_run_directory_contents(loader, tmp_path):
    s = do_run(tmp_path)
    run_dir = tmp_path / "runs" / "tiny_dqn" / "seed0"
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(
        ["config.yaml", "normalizer.json", "model.pt", "model_final.pt", "train_log.csv", "val_history.pkl",
         "summary.json"])
    assert json.loads((run_dir / "summary.json").read_text()) == json.loads(json.dumps(s))
    assert s["status"] == "ok" and s["notes"] == ""

    contract = ["run_id", "config_name", "parent", "group", "change", "algo", "seed", "git_commit", "timestamp",
                "device", "wall_time_s", "total_steps", "best_step", "val_portfolio_return", "val_market_return",
                "val_excess_return", "val_sharpe", "val_max_drawdown", "val_n_trades", "val_time_in_market",
                "val_action_dist", "train_last_return", "status", "notes"]
    assert set(contract) <= set(s)
    for k in METRICS:
        assert s[f"val_{k}"] == s[f"best_val_{k}"]  # unprefixed = best checkpoint
        assert s[f"final_val_{k}"] is not None
    assert s["total_steps"] == TOTAL_STEPS and s["final_step"] == TOTAL_STEPS
    assert s["best_step"] in range(EVAL_EVERY, TOTAL_STEPS + 1)
    assert s["select_metric"] == "excess_return" and isinstance(s["git_dirty"], bool)
    assert s["n_evals"] == TOTAL_STEPS // EVAL_EVERY and math.isfinite(s["train_last_return"])

    # resolved config: every DQNConfig value, seed, select_metric, normalizer path of this run
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert cfg["seed"] == 0 and cfg["train"]["select_metric"] == "excess_return"
    for k in ("buffer_size", "eps_start", "eps_end", "grad_clip", "batch_size", "target_update"):
        assert k in cfg["agent"]
    assert cfg["data"]["normalizer_path"] == str((run_dir / "normalizer.json").resolve())  # outside the repo
    assert splits.load_norm_stats(run_dir / "normalizer.json") == \
        splits.get_splits(train_cfg())["train"].attrs["norm_stats"]

    # train log: contract columns + extra val metrics and one action column per position
    log = pd.read_csv(run_dir / "train_log.csv")
    for col in ["step", "episode", "episode_return", "loss", "epsilon_or_entropy", "q_or_value_mean",
                "val_portfolio_return", "val_excess_return", "val_sharpe", "val_max_drawdown", "val_n_trades",
                "val_time_in_market", "val_act_-1", "val_act_0", "val_act_0.5", "val_act_1", "val_act_2"]:
        assert col in log.columns
    assert set(log["kind"]) == {"episode", "train", "eval", "final_eval"}
    assert log["step"].is_monotonic_increasing
    ev = log[log["kind"] == "eval"]
    assert ev["step"].tolist() == [200, 400, 600]
    np.testing.assert_allclose(ev.filter(like="val_act_").sum(axis=1), 1.0)
    assert log.loc[log["kind"] == "train", "val_excess_return"].isna().all()
    fin = log[log["kind"] == "final_eval"].iloc[0]
    assert fin["step"] == TOTAL_STEPS and fin["val_excess_return"] == pytest.approx(s["final_val_excess_return"])

    hist = pd.read_pickle(run_dir / "val_history.pkl")
    assert compute_metrics(hist) == {k: s[f"best_val_{k}"] for k in METRICS}


def test_best_checkpoint_reproduces_best_val_metrics(loader, tmp_path):
    s = do_run(tmp_path)
    run_dir = tmp_path / "runs" / "tiny_dqn" / "seed0"
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    best = DQNAgent.load(run_dir / "model.pt")
    m = compute_metrics(run_episode(best, envs.make_env(cfg, "val")))
    assert m == {k: s[f"best_val_{k}"] for k in METRICS}  # exact
    final = DQNAgent.load(run_dir / "model_final.pt")
    m = compute_metrics(run_episode(final, envs.make_env(cfg, "val")))
    assert m == {k: s[f"final_val_{k}"] for k in METRICS}


# --- selection ---------------------------------------------------------------------------------

@pytest.mark.parametrize("metric", ["excess_return", "sharpe", "portfolio_return"])
def test_selection_uses_select_metric(loader, tmp_path, metric):
    s = do_run(tmp_path, train_cfg(select_metric=metric))
    assert s["select_metric"] == metric
    rows = eval_rows(tmp_path / "runs" / "tiny_dqn" / "seed0")
    scores = rows[f"val_{metric}"].to_numpy()
    best = int(np.argmax(scores))  # first maximum = earliest wins ties
    assert s["best_step"] == rows["step"].iloc[best]
    assert s[f"best_val_{metric}"] == pytest.approx(scores.max())


def test_selection_strictly_better_earliest_wins(tmp_path):
    class Dummy:
        def __init__(self):
            self.saved = []

        def save(self, path):
            self.saved.append(path)

    tracker, agent = train.BestTracker("excess_return", tmp_path), Dummy()
    for step, score in [(1, 0.1), (2, 0.3), (3, 0.3), (4, float("nan")), (5, 0.2)]:
        tracker.offer(step, {"excess_return": score}, None, agent)
    assert tracker.step == 2 and len(agent.saved) == 2
    tracker = train.BestTracker("excess_return", tmp_path)
    tracker.offer(1, {"excess_return": float("nan")}, None, agent)
    assert tracker.step is None


@pytest.mark.parametrize("metric", ["max_drawdown", "n_trades", "market_return", "loss"])
def test_invalid_select_metric_rejected(loader, tmp_path, metric):
    with pytest.raises(ValueError, match="select_metric"):
        do_run(tmp_path, train_cfg(select_metric=metric))
    s = json.loads((tmp_path / "runs" / "tiny_dqn" / "seed0" / "summary.json").read_text())
    assert s["status"] == "failed" and "select_metric" in s["notes"]
    assert not loader.calls  # rejected before any data is loaded


# --- hard rule: no eval data -------------------------------------------------------------------

def test_training_never_loads_eval_period(loader, tmp_path):
    do_run(tmp_path)
    assert loader.calls
    val_end = ts(train_cfg()["data"]["val_end"])
    assert all(end <= val_end <= EVAL_START for _, end in loader.calls)


def test_check_no_eval_data_asserts(loader):
    cfg = small_cfg(val_start="2026-08-07", val_end="2026-08-17")
    train.check_no_eval_data({"val": envs.make_env(cfg, "val")})  # last candle 2026-08-16 23:00 is fine
    splits._build_splits.cache_clear()
    with pytest.raises(AssertionError, match="eval period"):
        train.check_no_eval_data({"eval": envs.make_env(small_cfg(normalize=False), "eval")})


# --- final evaluation path -----------------------------------------------------------------------

def test_notebook_evaluate_agent_is_verbatim():
    import inspect
    nb = json.loads((ROOT / "Project_Instruction_New_Class.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell = next(c for c in cells if c.startswith("def evaluate_agent"))
    assert inspect.getsource(evaluate_agent).rstrip("\n") == cell.rstrip("\n")


def test_resolved_config_runs_eval_with_notebook_evaluate_agent(loader, tmp_path):
    do_run(tmp_path)
    run_dir = tmp_path / "runs" / "tiny_dqn" / "seed0"
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    env_eval = envs.make_env(cfg, "eval")  # synthetic data; normalised with this run's normalizer.json
    agent = DQNAgent.load(run_dir / "model.pt")
    csv_path = tmp_path / "evaluation_results.csv"
    df = evaluate_agent(agent, env_eval, num_episodes=2, csv_path=csv_path)
    assert csv_path.exists() and len(df) == 2
    assert (df["steps"] == len(env_eval.unwrapped.df) - 1).all()
    assert np.isfinite(df[["portfolio_return", "market_return", "excess_return"]].to_numpy()).all()


def test_relative_normalizer_path_resolved_against_repo_root(loader, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(train, "ROOT", repo)
    monkeypatch.setattr(envs, "REPO_ROOT", repo)
    monkeypatch.chdir(repo)
    train.run(train_cfg(), 0, out="runs", verbose=False)  # run dir inside the "repo"
    cfg = yaml.safe_load((repo / "runs" / "tiny_dqn" / "seed0" / "config.yaml").read_text())
    assert cfg["data"]["normalizer_path"] == "runs/tiny_dqn/seed0/normalizer.json"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # a different CWD: the relative path must not depend on it
    env = envs.make_env(cfg, "eval")
    stats = splits.load_norm_stats(repo / cfg["data"]["normalizer_path"])
    assert env.unwrapped.df.attrs["norm_stats"] == stats
    assert envs.resolve_normalizer_path("/abs/normalizer.json") == Path("/abs/normalizer.json")
    assert train.portable_path(tmp_path / "x.json") == str((tmp_path / "x.json").resolve())


# --- statuses / overwrite / determinism --------------------------------------------------------

def test_failed_status_on_exception(loader, tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("injected failure")
    monkeypatch.setattr(train, "train_dqn", boom)
    with pytest.raises(RuntimeError, match="injected failure"):
        do_run(tmp_path)
    run_dir = tmp_path / "runs" / "tiny_dqn" / "seed0"
    s = json.loads((run_dir / "summary.json").read_text())
    assert s["status"] == "failed" and "RuntimeError: injected failure" in s["notes"]
    assert s["config_name"] == "tiny_dqn" and s["seed"] == 0 and s["wall_time_s"] is not None
    # a failed run is incomplete: the next run replaces it without --overwrite
    monkeypatch.undo()
    monkeypatch.setattr(splits, "_load_raw", loader)
    assert do_run(tmp_path)["status"] == "ok"


def test_diverged_status_stops_training(loader, tmp_path, monkeypatch):
    real_update = DQNAgent.update

    def update(self):
        out = real_update(self)
        if self.num_updates >= 150:
            out["loss"] = float("nan")
        return out
    monkeypatch.setattr(DQNAgent, "update", update)
    s = do_run(tmp_path)
    assert s["status"] == "diverged" and "non-finite" in s["notes"]
    # updates at steps 50, 52, ...: the 150th is at env step 50 + 2 * 149 = 348
    assert s["total_steps"] == 348 and s["total_steps_planned"] == TOTAL_STEPS
    assert s["best_step"] == 200 and s["final_val_excess_return"] is None
    log = pd.read_csv(tmp_path / "runs" / "tiny_dqn" / "seed0" / "train_log.csv")
    assert log["step"].max() <= 348 and "final_eval" not in set(log["kind"])


def test_refuses_to_overwrite_completed_run(loader, tmp_path):
    first = do_run(tmp_path)
    with pytest.raises(FileExistsError, match="--overwrite"):
        do_run(tmp_path)
    run_dir = tmp_path / "runs" / "tiny_dqn" / "seed0"
    assert json.loads((run_dir / "summary.json").read_text())["timestamp"] == first["timestamp"]
    assert do_run(tmp_path, overwrite=True)["status"] == "ok"


def test_same_seed_same_summary(loader, tmp_path):
    a = train.run(train_cfg(), 1, out=tmp_path / "a", verbose=False)
    b = train.run(train_cfg(), 1, out=tmp_path / "b", verbose=False)
    volatile = {"timestamp", "wall_time_s"}
    assert {k: v for k, v in a.items() if k not in volatile} == {k: v for k, v in b.items() if k not in volatile}
    ha = pd.read_pickle(tmp_path / "a" / "tiny_dqn" / "seed1" / "val_history.pkl")
    hb = pd.read_pickle(tmp_path / "b" / "tiny_dqn" / "seed1" / "val_history.pkl")
    pd.testing.assert_frame_equal(ha, hb)
    c = train.run(train_cfg(), 2, out=tmp_path / "c", verbose=False)
    assert c["final_val_portfolio_return"] != a["final_val_portfolio_return"]


def test_cli_and_baseline_config_select_metric(loader, tmp_path):
    base = yaml.safe_load((ROOT / "configs" / "dqn_baseline.yaml").read_text())
    assert base["train"]["select_metric"] == "excess_return"
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(train_cfg()))
    train.main(["--config", str(path), "--seed", "3", "--out", str(tmp_path / "runs"), "--quiet"])
    assert json.loads((tmp_path / "runs" / "tiny_dqn" / "seed3" / "summary.json").read_text())["status"] == "ok"
    with pytest.raises(SystemExit) as exc:
        train.main(["--config", str(path), "--seed", "3", "--out", str(tmp_path / "runs"), "--quiet"])
    assert exc.value.code == 1


def test_no_valid_checkpoint_is_failed(loader, tmp_path, monkeypatch):
    real = train.compute_metrics

    def nan_excess(history):
        return {**real(history), "excess_return": float("nan")}
    monkeypatch.setattr(train, "compute_metrics", nan_excess)
    s = do_run(tmp_path)
    run_dir = tmp_path / "runs" / "tiny_dqn" / "seed0"
    assert s["status"] == "failed" and "no valid checkpoint selected" in s["notes"]
    assert json.loads((run_dir / "summary.json").read_text())["status"] == "failed"
    assert s["best_step"] is None and s["val_excess_return"] is None
    assert not (run_dir / "model.pt").exists()
    # a failed run is incomplete: the next run replaces it without --overwrite
    monkeypatch.setattr(train, "compute_metrics", real)
    assert do_run(tmp_path)["status"] == "ok"


def test_cli_exits_nonzero_without_checkpoint(loader, tmp_path, monkeypatch):
    real = train.compute_metrics
    monkeypatch.setattr(train, "compute_metrics", lambda h: {**real(h), "excess_return": float("nan")})
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(train_cfg()))
    with pytest.raises(SystemExit) as exc:
        train.main(["--config", str(path), "--seed", "0", "--out", str(tmp_path / "runs"), "--quiet"])
    assert exc.value.code == 1


def test_diverged_before_first_eval_notes_missing_checkpoint(loader, tmp_path, monkeypatch):
    real_update = DQNAgent.update

    def update(self):
        out = real_update(self)
        if self.num_updates >= 30:  # env step 50 + 2 * 29 = 108 < first eval at 200
            out["q_mean"] = float("inf")
        return out
    monkeypatch.setattr(DQNAgent, "update", update)
    s = do_run(tmp_path)
    assert s["status"] == "diverged" and s["total_steps"] == 108
    assert "non-finite" in s["notes"] and "no valid checkpoint selected" in s["notes"]
    assert s["best_step"] is None and s["n_evals"] == 0
    assert json.loads((tmp_path / "runs" / "tiny_dqn" / "seed0" / "summary.json").read_text()) == \
        json.loads(json.dumps(s))


# --- greedy evaluation on the train split --------------------------------------------------------

@pytest.mark.parametrize("max_duration", ["max", 48])
def test_train_split_metrics_full_length_and_reproducible(loader, tmp_path, max_duration):
    from src.utils import set_seed
    cfg = train_cfg()
    cfg["env"]["max_episode_duration"] = max_duration
    s = do_run(tmp_path, cfg, seed=2)
    run_dir = tmp_path / "runs" / "tiny_dqn" / "seed2"
    for prefix in ("best_train_", "final_train_"):
        for k in METRICS:
            assert s[prefix + k] is not None
    resolved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert resolved["env"]["max_episode_duration"] == max_duration  # training config unchanged
    full = {**resolved, "env": {**resolved["env"], "max_episode_duration": "max"}}
    n_train = len(splits.get_splits(resolved)["train"])
    for prefix, ckpt in (("best_train_", "model.pt"), ("final_train_", "model_final.pt")):
        set_seed(2)
        hist = run_episode(DQNAgent.load(run_dir / ckpt), envs.make_env(full, "train"))
        assert len(hist) == n_train  # whole train split, not a 48-step window
        assert compute_metrics(hist) == {k: s[prefix + k] for k in METRICS}
    # train_split_metrics itself is deterministic (re-seeds before the episode)
    agent = DQNAgent.load(run_dir / "model.pt")
    np.random.seed(123)
    a = train.train_split_metrics(agent, resolved, 2)
    np.random.seed(456)
    assert train.train_split_metrics(agent, resolved, 2) == a


def test_train_split_metrics_null_when_diverged_before_any_checkpoint(loader, tmp_path, monkeypatch):
    real_update = DQNAgent.update

    def update(self):
        out = real_update(self)
        if self.num_updates >= 30:
            out["loss"] = float("nan")
        return out
    monkeypatch.setattr(DQNAgent, "update", update)
    s = do_run(tmp_path)
    assert s["status"] == "diverged"
    assert all(s[p + k] is None for p in ("best_train_", "final_train_") for k in METRICS)


def test_summary_keys_shared_with_sweep(loader, tmp_path):
    from src import sweep
    from src.run_summary import SUMMARY_KEYS
    s = do_run(tmp_path)
    assert list(s) == list(SUMMARY_KEYS)
    on_disk = json.loads((tmp_path / "runs" / "tiny_dqn" / "seed0" / "summary.json").read_text())
    assert list(on_disk) == list(SUMMARY_KEYS)
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(train_cfg()))
    job = sweep.expand_jobs(sweep.load_configs([cfg_path]), seeds=[0])[0]
    sweep.write_failed_summary(job, tmp_path / "crashed", "killed", None)
    crashed = json.loads((tmp_path / "crashed" / "summary.json").read_text())
    assert set(crashed) == set(on_disk)
    assert crashed["total_steps_planned"] == on_disk["total_steps_planned"] == TOTAL_STEPS


# --- git_info: run outputs under runs/ never make a run dirty --------------------------------

def test_git_info_ignores_runs_dir(tmp_path):
    import subprocess

    from src.run_summary import git_info

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, timeout=30)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "runs" / "r" / "seed0").mkdir(parents=True)
    (tmp_path / "runs" / "r" / "seed0" / "summary.json").write_text("{}\n")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    commit, dirty = git_info(tmp_path)
    assert len(commit) == 40 and dirty is False

    (tmp_path / "runs" / "r" / "seed0" / "summary.json").write_text('{"status": "ok"}\n')  # modified tracked
    (tmp_path / "runs" / "x").write_text("new\n")                                            # untracked
    assert git_info(tmp_path)[1] is False

    (tmp_path / "src" / "b.py").write_text("y = 2\n")  # untracked, non-ignored source file
    assert git_info(tmp_path)[1] is True
    (tmp_path / "src" / "b.py").unlink()
    assert git_info(tmp_path)[1] is False
    (tmp_path / "src" / "a.py").write_text("x = 2\n")  # modified tracked source file
    assert git_info(tmp_path)[1] is True


def test_filled_known_gap_noted_in_summary(tmp_path, monkeypatch):
    gap = pd.Timestamp("2026-05-10 13:00", tz="UTC")  # inside the tiny config's train split
    splits._build_splits.cache_clear()
    monkeypatch.setattr(splits, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(splits, "KNOWN_GAPS", frozenset({gap}))
    full = synthetic_ohlcv()
    monkeypatch.setattr(splits, "_download",
                        lambda s, e: full.loc[(full.index >= s) & (full.index < e)].drop(index=[gap]))
    try:
        s = do_run(tmp_path, cfg=train_cfg(total_steps=200, eval_every=200))
    finally:
        splits._build_splits.cache_clear()
    assert s["status"] == "ok" and s["notes"] == f"filled known gap(s): {gap.isoformat()}"


def test_no_filled_gap_note_without_gaps(loader, tmp_path):
    s = do_run(tmp_path, cfg=train_cfg(total_steps=200, eval_every=200))
    assert s["status"] == "ok" and s["notes"] == ""
