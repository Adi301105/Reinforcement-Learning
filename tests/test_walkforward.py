"""Tests for walk-forward validation (W6): fold expansion (src/folds.py), the sweep's --folds mode,
the summary fold fields and per-fold leakage checks in train.py, the select_metric invariant, the
seed ensemble (src/agents/ensemble.py, src/ensemble_eval.py) and src/walkforward_report.py.

Offline: real training only on synthetic data with tiny total_steps; the sweep uses a fake trainer.
"""

import datetime as dt
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src import ensemble_eval, folds, splits, sweep, train, walkforward_report as wfr
from src.agents.dqn import DQNAgent, DQNConfig
from src.agents.ensemble import EnsembleAgent
from src.envs import make_env
from src.metrics import compute_metrics, run_episode
from src.run_summary import SUMMARY_KEYS
from tests.test_configs import long_synthetic_ohlcv
from tests.test_stubs import ROOT, FakeLoader, small_cfg
from tests.test_sweep import FAKE

WF3 = ROOT / "configs" / "folds" / "wf3.yaml"


def ts(s):
    return pd.Timestamp(s, tz="UTC")


# --- 1. fold sets and fold expansion --------------------------------------------------------------

def test_eval_start_matches_splits():
    assert folds.EVAL_START == splits.EVAL_START


def test_wf3_fold_set():
    fs = folds.load_fold_set(WF3)
    assert fs["name"] == "wf3"
    assert fs["folds"] == [(ts("2026-02-17"), ts("2026-04-17")), (ts("2026-04-17"), ts("2026-06-17")),
                           (ts("2026-06-17"), ts("2026-08-17"))]


@pytest.mark.parametrize("years, starts", [
    (1, ["2025-02-17", "2025-04-17", "2025-06-17"]),
    (2, ["2024-02-17", "2024-04-17", "2024-06-17"]),
])
def test_fold_dates_and_derived_config(years, starts):
    fs = folds.load_fold_set(WF3)
    base = yaml.safe_load((ROOT / "configs" / "dqn_dueling.yaml").read_text())
    if years != 1:
        base["data"]["train_years"] = years
    for k, start in enumerate(starts, 1):
        d = folds.derive_fold_config(base, fs, k)
        assert d["data"]["train_start"] == dt.date.fromisoformat(start)
        assert (d["data"]["val_start"], d["data"]["val_end"]) == tuple(
            w.date() for w in fs["folds"][k - 1])
        assert d["name"] == base["name"] and d["fold"] == k and d["fold_set"] == "wf3"
        # nothing else changes, and the original config is not modified
        rest = {key: v for key, v in d.items() if key not in ("fold", "fold_set", "data")}
        assert rest == {key: v for key, v in base.items() if key != "data"}
        assert {key: v for key, v in d["data"].items() if key not in ("train_start", "val_start", "val_end")} == \
            {key: v for key, v in base["data"].items() if key not in ("train_start", "val_start", "val_end")}
    assert base["data"]["train_start"] == dt.date(2025, 8, 17) and "fold" not in base


def test_calendar_years_leap_day():
    d = folds.fold_dates(ts("2028-02-29"), ts("2028-03-29"), 1)
    assert d["train_start"] == ts("2027-02-28")


@pytest.mark.parametrize("windows, match", [
    ([], "no folds"),
    ([("2026-02-17", "2026-04-17"), ("2026-04-18", "2026-06-17")], "contiguous"),
    ([("2026-02-17", "2026-04-17"), ("2026-04-01", "2026-06-17")], "contiguous"),   # overlap
    ([("2026-04-17", "2026-06-17"), ("2026-02-17", "2026-04-17")], "contiguous"),   # out of order
    ([("2026-06-17", "2026-08-18")], "EVAL_START"),
    ([("2026-04-17", "2026-04-17")], "not before"),
])
def test_invalid_fold_sets_rejected(tmp_path, windows, match):
    path = tmp_path / "f.yaml"
    path.write_text(yaml.safe_dump({"name": "x", "folds": [{"val_start": a, "val_end": b} for a, b in windows]}))
    with pytest.raises(ValueError, match=match):
        folds.load_fold_set(path)


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True])
def test_invalid_train_years_rejected(bad):
    fs = folds.load_fold_set(WF3)
    with pytest.raises(ValueError, match="train_years"):
        folds.derive_fold_config({"name": "a", "data": {"train_years": bad}}, fs, 1)


def test_plain_run_ignores_train_years():
    """get_splits / make_env of a non-fold config are unaffected by data.train_years."""
    cfg = small_cfg()
    splits._build_splits.cache_clear()
    fake = FakeLoader(long_synthetic_ohlcv())
    try:
        splits._load_raw, real = fake, splits._load_raw
        a = splits.get_splits(cfg)
        b = splits.get_splits({**cfg, "data": {**cfg["data"], "train_years": 2}})
    finally:
        splits._load_raw = real
        splits._build_splits.cache_clear()
    for name in ("train", "val"):
        pd.testing.assert_frame_equal(a[name], b[name])
    DQNConfig.from_cfg({**cfg, "agent": {"algo": "dqn"}})


# --- 2. sweep --folds ----------------------------------------------------------------------------

def write_cfg(path, name, seeds=(0, 1), **data):
    cfg = {"name": name, "parent": "dqn_dueling", "group": "training", "change": "x", "agent": {"algo": "dqn"},
           "data": {"train_start": dt.date(2025, 8, 17), "val_start": dt.date(2026, 6, 17),
                    "val_end": dt.date(2026, 8, 17), "feature_set": "default", "normalize": True, **data},
           "train": {"total_steps": 99}, "seeds": list(seeds)}
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def fold_fake(tmp_path):
    """Fake trainer whose --out is the job's per-fold out dir (as src.train gets it)."""
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE)
    modes, events = tmp_path / "modes.json", tmp_path / "events"
    modes.write_text("{}")
    events.mkdir()

    def command(job, out, overwrite):
        return [sys.executable, str(script), str(job.out_dir(out)), job.name, str(job.seed), str(modes), str(events)]
    return SimpleNamespace(command=command, modes=modes, out=tmp_path / "runs")


def test_fold_jobs_dirs_and_derived_configs(tmp_path):
    a = write_cfg(tmp_path / "a.yaml", "a")
    b = write_cfg(tmp_path / "b.yaml", "b", seeds=[3], train_years=2)
    out = tmp_path / "runs"
    fs = folds.load_fold_set(WF3)
    derived = sweep.expand_fold_configs(sweep.load_configs([a, b]), fs, out)
    jobs = sweep.expand_jobs(derived)
    assert [(j.name, j.fold, j.seed) for j in jobs] == \
        [("a", k, s) for k in (1, 2, 3) for s in (0, 1)] + [("b", k, 3) for k in (1, 2, 3)]
    j = jobs[0]
    assert j.run_dir(out) == out / "wf3" / "fold1" / "a" / "seed0"
    assert j.config_path == (out / "wf3" / "fold1" / "a" / "config_fold.yaml").resolve()
    assert (j.fold, j.fold_set, j.train_start, j.val_start, j.val_end) == \
        (1, "wf3", "2025-02-17", "2026-02-17", "2026-04-17")
    assert (jobs[-1].train_start, jobs[-1].val_start, jobs[-1].val_end) == ("2024-06-17", "2026-06-17", "2026-08-17")
    cmd = sweep.train_command(j, out, overwrite=False)
    assert cmd[cmd.index("--out") + 1] == str(out / "wf3" / "fold1")
    assert not j.config_path.exists()  # expansion is pure
    sweep.write_fold_configs(derived)
    cfg = yaml.safe_load(jobs[-1].config_path.read_text())
    assert cfg["name"] == "b" and cfg["fold"] == 3 and cfg["fold_set"] == "wf3"
    assert cfg["data"]["train_start"] == dt.date(2024, 6, 17) and cfg["data"]["train_years"] == 2
    # without folds: unchanged layout and job fields
    plain = sweep.expand_jobs(sweep.load_configs([a]))[0]
    assert plain.run_dir(out) == out / "a" / "seed0" and plain.fold is None and plain.fold_set is None
    assert sweep.train_command(plain, out, False)[sweep.train_command(plain, out, False).index("--out") + 1] == str(out)


def test_fold_sweep_resume_and_failed_summary(fold_fake, tmp_path):
    a = write_cfg(tmp_path / "a.yaml", "a")
    derived = sweep.expand_fold_configs(sweep.load_configs([a]), folds.load_fold_set(WF3), fold_fake.out)
    sweep.write_fold_configs(derived)
    jobs = sweep.expand_jobs(derived)
    # the fake trainer keys modes by name/seed: crash seed 1 in every fold
    fold_fake.modes.write_text(json.dumps({"a/1": "crash"}))
    res = sweep.Sweep(jobs, out=fold_fake.out, command=fold_fake.command, verbose=False, workers=4).run()
    st = {(r["job"].fold, r["job"].seed): r["status"] for r in res}
    assert st == {(k, s): ("failed" if s == 1 else "ok") for k in (1, 2, 3) for s in (0, 1)}
    for k in (1, 2, 3):
        d = fold_fake.out / "wf3" / f"fold{k}" / "a"
        assert (d / "seed0" / "sweep.log").exists() and not list(d.glob(".seed*.sweep.log"))
        assert (d / "config_fold.yaml").exists()
    s = sweep.read_summary(fold_fake.out / "wf3" / "fold2" / "a" / "seed1")
    assert list(s) == list(SUMMARY_KEYS) and s["status"] == "failed"
    assert s["run_id"] == "a_wf3f2_seed1"
    assert (s["fold"], s["fold_set"], s["train_start"], s["val_start"], s["val_end"]) == \
        (2, "wf3", "2025-04-17", "2026-04-17", "2026-06-17")
    # resume: only the failed run of each fold reruns
    fold_fake.modes.write_text("{}")
    res = sweep.Sweep(jobs, out=fold_fake.out, command=fold_fake.command, verbose=False, workers=4).run()
    st = {(r["job"].fold, r["job"].seed): r["status"] for r in res}
    assert st == {(k, s): ("ok" if s == 1 else "skipped") for k in (1, 2, 3) for s in (0, 1)}
    # sweep report pools folds and has a fold column
    runs = sweep.collect(jobs, fold_fake.out)
    assert runs["fold"].tolist() == [1, 1, 2, 2, 3, 3] and set(runs["status"]) == {"ok"}
    assert "fold" not in sweep.collect(sweep.expand_jobs(sweep.load_configs([a])), fold_fake.out).columns


def test_sweep_cli_folds_report_only_writes_nothing(tmp_path, monkeypatch, capsys):
    a = write_cfg(tmp_path / "a.yaml", "a")
    monkeypatch.setattr(sweep.Sweep, "run", lambda self: pytest.fail("report-only must not run jobs"))
    out = tmp_path / "runs"
    assert sweep.main(["--configs", str(a), "--out", str(out), "--folds", str(WF3), "--report-only"]) == 0
    assert "missing 6" in capsys.readouterr().out and not out.exists()


# --- 2b. train.py: summary fold fields and per-fold leakage checks -----------------------------

@pytest.fixture
def long_loader(monkeypatch):
    splits._build_splits.cache_clear()
    fake = FakeLoader(long_synthetic_ohlcv())
    monkeypatch.setattr(splits, "_load_raw", fake)
    yield fake
    splits._build_splits.cache_clear()


def tiny_cfg(name="tiny", **train_overrides):
    cfg = small_cfg()
    cfg.update(name=name, parent="tiny_parent", change="x", group="training", seeds=[0, 1])
    cfg["agent"] = {"algo": "dqn", "double": False, "dueling": True, "n_step": 1, "hidden": [16, 16],
                    "lr": 1e-3, "gamma": 0.99, "batch_size": 16, "learning_starts": 50, "train_freq": 2,
                    "target_update": 100, "eps_decay_steps": 300}
    cfg["train"] = {"total_steps": 400, "eval_every": 150, "device": "cpu", "log_every": 100, **train_overrides}
    return cfg


def tiny_fold_set():
    return {"name": "wft", "folds": [(ts("2026-05-11"), ts("2026-05-21")), (ts("2026-05-21"), ts("2026-05-31"))]}


def test_train_summary_fold_fields(long_loader, tmp_path):
    fs = tiny_fold_set()
    cfg = folds.derive_fold_config({**tiny_cfg(), "data": {**tiny_cfg()["data"], "train_years": 1}}, fs, 2)
    s = train.run(cfg, 0, out=tmp_path / "runs" / "wft" / "fold2", verbose=False)
    assert s["status"] == "ok" and list(s) == list(SUMMARY_KEYS)
    assert (s["fold"], s["fold_set"], s["train_start"], s["val_start"], s["val_end"]) == \
        (2, "wft", "2025-05-21", "2026-05-21", "2026-05-31")
    assert s["run_id"] == "tiny_wftf2_seed0"
    run_dir = tmp_path / "runs" / "wft" / "fold2" / "tiny" / "seed0"
    resolved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert resolved["fold"] == 2 and resolved["fold_set"] == "wft" and resolved["data"]["train_years"] == 1
    # the train data really is the year before the val window
    env = make_env(resolved, "train")
    assert env.unwrapped.df.index.min() == pd.Timestamp("2025-05-21")
    assert env.unwrapped.df.index.max() == pd.Timestamp("2026-05-20 23:00")
    # non-fold run: fold / fold_set null, dates filled
    p = train.run(tiny_cfg("plain"), 0, out=tmp_path / "runs", verbose=False)
    assert (p["fold"], p["fold_set"], p["train_start"], p["val_start"], p["val_end"]) == \
        (None, None, "2026-05-01", "2026-05-21", "2026-05-31")
    assert p["run_id"] == "plain_seed0"


def test_run_id_unique_per_fold():
    from src.run_summary import make_run_id
    assert make_run_id("dqn_dueling", 0) == "dqn_dueling_seed0"
    assert make_run_id("dqn_dueling", 0, 2, "wf3") == "dqn_dueling_wf3f2_seed0"


def test_train_warns_train_years_without_fold(long_loader, tmp_path, capsys):
    cfg = tiny_cfg("plain2y")
    cfg["data"]["train_years"] = 2
    assert train.run(cfg, 0, out=tmp_path / "runs", verbose=False)["status"] == "ok"
    err = capsys.readouterr().err
    assert "warning: plain2y: data.train_years = 2 is used only with src.sweep --folds" in err
    # no warning for the default, nor for a fold run
    cfg1 = tiny_cfg("plain1y")
    cfg1["data"]["train_years"] = 1
    train.run(cfg1, 0, out=tmp_path / "runs", verbose=False)
    fold_cfg = folds.derive_fold_config(cfg, tiny_fold_set(), 1)
    train.run(fold_cfg, 0, out=tmp_path / "runs" / "wft" / "fold1", verbose=False)
    assert "train_years" not in capsys.readouterr().err


def _fake_env(index):
    return SimpleNamespace(unwrapped=SimpleNamespace(df=pd.DataFrame(index=pd.DatetimeIndex(index))))


def test_check_split_bounds():
    cfg = {"data": {"train_start": dt.date(2025, 2, 17), "val_start": dt.date(2026, 2, 17),
                    "val_end": dt.date(2026, 4, 17)}}
    ok_train = _fake_env(["2025-02-17 00:00", "2026-02-16 23:00"])
    ok_val = _fake_env(["2026-02-17 00:00", "2026-04-16 23:00"])
    train.check_split_bounds({"train": ok_train, "val": ok_val}, cfg)
    for split, env in [("train", _fake_env(["2025-02-17", "2026-02-17 00:00"])),     # train reaches val
                       ("train", _fake_env(["2025-02-16 23:00", "2026-02-16"])),     # before train_start
                       ("val", _fake_env(["2026-02-16 23:00", "2026-04-16"])),       # val starts early
                       ("val", _fake_env(["2026-02-17", "2026-04-17 00:00"]))]:      # val reaches val_end
        with pytest.raises(AssertionError, match="not inside"):
            train.check_split_bounds({split: env}, cfg)


# --- 4. select_metric changes only which checkpoint is kept ------------------------------------

def test_select_metric_does_not_change_final_weights(long_loader, tmp_path):
    a = train.run(tiny_cfg(select_metric="excess_return"), 1, out=tmp_path / "a", verbose=False)
    b = train.run(tiny_cfg(select_metric="sharpe"), 1, out=tmp_path / "b", verbose=False)
    wa = torch.load(tmp_path / "a" / "tiny" / "seed1" / "model_final.pt", weights_only=True)["q_state_dict"]
    wb = torch.load(tmp_path / "b" / "tiny" / "seed1" / "model_final.pt", weights_only=True)["q_state_dict"]
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
    for k in ("final_val_excess_return", "final_val_sharpe", "final_val_n_trades", "final_train_sharpe"):
        assert a[k] == b[k]
    assert a["select_metric"] == "excess_return" and b["select_metric"] == "sharpe"


# --- 5. ensemble -----------------------------------------------------------------------------

class FakeQ:
    def __init__(self, q, obs_dim=3):
        self.q, self.obs_dim, self.n_actions = np.asarray(q, float), obs_dim, len(q)

    def q_values(self, state):
        return self.q


def test_ensemble_mean_q_argmax_hand_checked():
    a, b = FakeQ([1.0, 0.0, 0.2]), FakeQ([0.0, 0.9, 0.3])
    ens = EnsembleAgent([a, b])
    # means: [0.5, 0.45, 0.25] -> action 0, although b alone would pick 1
    np.testing.assert_allclose(ens.q_values(None), [0.5, 0.45, 0.25])
    assert ens.choose_action_eval(None) == 0
    c = FakeQ([0.0, 0.3, 0.0])
    assert EnsembleAgent([a, b, c]).choose_action_eval(None) == 1   # [1/3, 0.4, 1/6]


def test_ensemble_mismatch_raises():
    with pytest.raises(ValueError, match="differ"):
        EnsembleAgent([FakeQ([0, 1, 2]), FakeQ([0, 1])])
    with pytest.raises(ValueError, match="differ"):
        EnsembleAgent([FakeQ([0, 1], obs_dim=3), FakeQ([0, 1], obs_dim=4)])
    with pytest.raises(ValueError):
        EnsembleAgent([])


def test_ensemble_of_one_equals_member(tmp_path):
    torch.manual_seed(0)
    agent = DQNAgent(7, 5, DQNConfig(hidden=[16, 16], dueling=True))
    agent.save(tmp_path / "m.pt")
    ens = EnsembleAgent.from_paths([tmp_path / "m.pt"])
    states = np.random.default_rng(0).normal(size=(500, 7)).astype(np.float32)
    assert [ens.choose_action_eval(s) for s in states] == [agent.choose_action_eval(s) for s in states]


def test_ensemble_eval_on_synthetic_runs(long_loader, tmp_path):
    fs = tiny_fold_set()
    root = tmp_path / "runs" / "wft"
    cfg = folds.derive_fold_config(tiny_cfg(), fs, 1)
    for seed in (0, 1):
        train.run(cfg, seed, out=root / "fold1", verbose=False)
    cdir = root / "fold1" / "tiny"
    s = ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=(0, 1))
    assert s["members"] == [0, 1] and s["weights"] == "final" and (s["fold"], s["fold_set"]) == (1, "wft")
    assert (s["val_start"], s["val_end"]) == ("2026-05-11", "2026-05-21")
    on_disk = json.loads((cdir / "ensemble_final_mean_q_s0-1" / "summary.json").read_text())
    assert on_disk["config_name"] == "tiny" and on_disk["val_excess_return"] == pytest.approx(s["val_excess_return"])
    # same result as a hand-built ensemble on the member's val env
    resolved = yaml.safe_load((cdir / "seed0" / "config.yaml").read_text())
    ens = EnsembleAgent.from_paths([cdir / f"seed{k}" / "model_final.pt" for k in (0, 1)])
    m = compute_metrics(run_episode(ens, make_env(resolved, "val")))
    assert m["excess_return"] == s["val_excess_return"] and m["n_trades"] == s["val_n_trades"]
    hist = pd.read_pickle(cdir / "ensemble_final_mean_q_s0-1" / "val_history.pkl")
    assert compute_metrics(hist)["sharpe"] == s["val_sharpe"]
    # members with different normalization -> refuse
    norm = json.loads((cdir / "seed1" / "normalizer.json").read_text())
    norm["std"]["feature_close"] *= 1.5
    (cdir / "seed1" / "normalizer.json").write_text(json.dumps(norm))
    with pytest.raises(ValueError, match="normaliz"):
        ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=(0, 1))
    # members with a different data section -> refuse
    (cdir / "seed1" / "normalizer.json").write_text((cdir / "seed0" / "normalizer.json").read_text())
    c1 = yaml.safe_load((cdir / "seed1" / "config.yaml").read_text())
    c1["data"]["train_start"] = "2025-05-12"
    (cdir / "seed1" / "config.yaml").write_text(yaml.safe_dump(c1))
    with pytest.raises(ValueError, match=r"differs .*\['data'\]"):
        ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=(0, 1))


def test_ensemble_eval_refuses_members_of_different_configs(long_loader, tmp_path):
    cdir = tmp_path / "wft" / "fold1" / "tiny"
    cfg = folds.derive_fold_config(tiny_cfg(), tiny_fold_set(), 1)
    for seed in (0, 1):
        train.run(cfg, seed, out=cdir.parent, verbose=False)
    c1 = yaml.safe_load((cdir / "seed1" / "config.yaml").read_text())
    assert c1["seed"] == 1 and c1["data"]["normalizer_path"].endswith("seed1/normalizer.json")
    # seed and normalizer_path differ already, and are allowed to
    assert ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=(0, 1))["members"] == [0, 1]
    c1["agent"]["lr"] = 3e-4
    (cdir / "seed1" / "config.yaml").write_text(yaml.safe_dump(c1, sort_keys=False))
    with pytest.raises(ValueError, match=r"differs .*\['agent'\]"):
        ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=(0, 1))
    c1["agent"]["lr"], c1["name"] = cfg["agent"]["lr"], "other"
    (cdir / "seed1" / "config.yaml").write_text(yaml.safe_dump(c1, sort_keys=False))
    with pytest.raises(ValueError, match=r"differs .*\['name'\]"):
        ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=(0, 1))


# --- 6. walk-forward report on hand-made summaries -------------------------------------------

def hand_summary(parent, ex, sh, best_ex=0.0, best_sh=0.0, status="ok", trades=100, short=0.5, train_sh=5.0,
                 market=-0.1):
    return {"status": status, "parent": parent, "final_val_excess_return": ex, "final_val_sharpe": sh,
            "best_val_excess_return": best_ex, "best_val_sharpe": best_sh, "final_val_n_trades": trades,
            "final_val_action_dist": {"-1": short, "0": 1 - short}, "final_train_sharpe": train_sh,
            "val_market_return": market}


def write_hand_runs(root):
    """parent P and child C, 2 folds x seeds 0, 1 (seed 1 of C fold 2 missing, seed 0 of P fold 2 failed)."""
    market = {1: -0.1, 2: 0.2}
    data = {
        ("P", 1, 0): hand_summary(None, 0.10, 1.0, market=market[1]),
        ("P", 1, 1): hand_summary(None, 0.20, 2.0, market=market[1]),
        ("P", 2, 0): {"status": "failed", "parent": None},
        ("P", 2, 1): hand_summary(None, 0.00, 0.0, market=market[2]),
        ("C", 1, 0): hand_summary("P", 0.15, 1.5, best_ex=0.3, best_sh=3.0, trades=50, short=0.2, train_sh=4.0,
                                  market=market[1]),
        ("C", 1, 1): hand_summary("P", 0.05, 0.5, best_ex=0.1, best_sh=1.0, trades=150, short=0.4, train_sh=3.0,
                                  market=market[1]),
        ("C", 2, 0): hand_summary("P", -0.10, -1.0, best_ex=0.2, best_sh=2.0, trades=100, short=0.6,
                                  train_sh=2.0, market=market[2]),
    }
    for (name, k, s), summ in data.items():
        d = root / f"fold{k}" / name / f"seed{s}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(summ))
    for name, k, ex, sh in [("P", 1, 0.05, 0.5), ("P", 2, 0.1, 1.0), ("C", 1, 0.2, 2.0), ("C", 2, 0.0, 0.0)]:
        d = root / f"fold{k}" / name / "ensemble_final"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"val_excess_return": ex, "val_sharpe": sh, "members": [0, 1],
                                                    "val_market_return": market[k]}))


def test_walkforward_report_aggregation(tmp_path):
    root = tmp_path / "wf"
    write_hand_runs(root)
    summ, market, fold_list, runs, _ = wfr.build(root, seeds=[0, 1])
    assert fold_list == [1, 2] and market == {1: pytest.approx(-0.1), 2: pytest.approx(0.2)}
    c, p = summ["C"], summ["P"]
    assert c["parent"] == "P" and p["parent"] is None
    assert c["counts"] == {"ok": 3, "diverged": 0, "failed": 0, "missing": 1}
    assert p["counts"] == {"ok": 3, "diverged": 0, "failed": 1, "missing": 0}
    m, s, n = c[("final", "val_excess_return", "all")]
    assert (m, n) == (pytest.approx(0.1 / 3), 3) and s == pytest.approx(np.std([0.15, 0.05, -0.10], ddof=1))
    m, s, n = c[("final", "val_excess_return", 1)]
    assert (m, s, n) == (pytest.approx(0.10), pytest.approx(np.std([0.15, 0.05], ddof=1)), 2)
    m, s, n = c[("final", "val_excess_return", 2)]
    assert m == pytest.approx(-0.10) and math.isnan(s) and n == 1
    assert c[("best", "val_sharpe", "all")][0] == pytest.approx(2.0)
    # paired: fold1 seed0 0.15 > 0.10 yes; fold1 seed1 0.05 > 0.20 no; fold2 seed0 parent failed; fold2 seed1 missing
    assert c["beats_parent"] == (1, 2)
    assert c["final_val_n_trades"][0] == pytest.approx(100.0)
    assert c["final_val_short_share"][0] == pytest.approx(0.4)
    # gaps: 4 - 1.5, 3 - 0.5, 2 - (-1)
    assert c["final_sharpe_gap"][0] == pytest.approx((2.5 + 2.5 + 3.0) / 3)
    assert c["ens"] == {1: (0.2, 2.0), 2: (0.0, 0.0)}
    assert c["ens_mean"][:2] == (pytest.approx(0.1), pytest.approx(1.0))
    assert c["ens_beats_parent"] == {1: True, 2: False}

    # parent override from the CLI wins over the summaries' parent field
    summ2, *_ = wfr.build(root, seeds=[0, 1], parent_map=wfr.parse_parent_map(["P=C"]))
    assert summ2["P"]["parent"] == "C" and summ2["P"]["beats_parent"] == (1, 2)

    md = wfr.markdown(summ, market, fold_list)
    assert "| C | P | 3/0/0/1 | +3.3% ± 12.6 |" in md and "| 1/2 |" in md
    assert "1/2 (f1 yes, f2 no)" in md
    assert "| -10.0% | +20.0% |" in md
    out_md, out_csv = tmp_path / "r.md", tmp_path / "r.csv"
    assert wfr.main(["--root", str(root), "--seeds", "0", "1", "--out", str(out_md), "--csv", str(out_csv)]) == 0
    t = pd.read_csv(out_csv)
    assert list(t.columns) == ["config_name", "parent", "fold", "variant", "metric", "stat", "value"]
    row = t[(t.config_name == "C") & (t.fold == "all") & (t.variant == "final")
            & (t.metric == "val_excess_return") & (t.stat == "mean")]
    assert row["value"].item() == pytest.approx(0.1 / 3)
    assert t[(t.config_name == "C") & (t.metric == "beats_parent") & (t.stat == "k")]["value"].item() == 1
    assert t[(t.config_name == "market") & (t.fold == "2")]["value"].item() == pytest.approx(0.2)


def test_report_shows_missing_configs_and_folds(tmp_path):
    root = tmp_path / "wf"
    write_hand_runs(root)
    summ, *_ = wfr.build(root, seeds=[0, 1, 2], configs=["C", "X"])
    assert summ["X"]["counts"]["missing"] == 6 and summ["C"]["counts"]["missing"] == 3
    assert summ["X"]["beats_parent"] is None
    md = wfr.markdown(summ, {1: math.nan, 2: math.nan}, [1, 2])
    assert "| X | — | 0/0/0/6 | n/a |" in md and "missing" in md
