"""Tests for src/sweep.py (issue #1): job expansion, resume/skip, crash marking, concurrency, report.

No real training: the child command is replaced by a fake trainer script (FAKE below) whose
behaviour per job comes from a JSON file of modes.
"""

import json
import math
import sys
import threading
import time

import pandas as pd
import pytest
import yaml

from src import sweep

FAKE = r'''
import json, sys, time, os
from pathlib import Path
out, name, seed, modes_path, events = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
mode = json.loads(Path(modes_path).read_text()).get(f"{name}/{seed}", "ok")
run_dir = Path(out) / name / f"seed{seed}"
t0 = time.time()
print(f"fake trainer {name} seed{seed} mode {mode}")
then_sleep = 0.0
if mode.startswith("okthensleep"):
    then_sleep, mode = float(mode.split(":")[1]), "ok"
if mode.startswith("sleep"):
    time.sleep(float(mode.split(":")[1]))
    mode = "ok"
if mode == "crash":
    print("Traceback (most recent call last):\nMemoryError: fake out of memory", file=sys.stderr)
    sys.exit(3)
if mode == "exit0":
    sys.exit(0)
prev = run_dir / "summary.json"
attempt = json.loads(prev.read_text()).get("attempt", 0) + 1 if prev.exists() else 1
run_dir.mkdir(parents=True, exist_ok=True)
status = {"ok": "ok", "diverged": "diverged", "failed": "failed"}[mode]
prev.write_text(json.dumps({"config_name": name, "seed": seed, "status": status, "attempt": attempt,
                            "omp": os.environ.get("OMP_NUM_THREADS"), "cwd": os.getcwd(),
                            "notes": "train.py failure" if status == "failed" else ""}))
Path(events, f"{name}_{seed}_{os.getpid()}.json").write_text(json.dumps([t0, time.time()]))
time.sleep(then_sleep)
sys.exit(1 if status == "failed" else 0)
'''


def write_cfg(path, name, seeds=(0, 1, 2), **extra):
    cfg = {"name": name, "parent": "dqn_baseline", "group": "algo", "change": "x", "agent": {"algo": "dqn"},
           "seeds": list(seeds), **extra}
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture
def fake(tmp_path):
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE)
    modes = tmp_path / "modes.json"
    modes.write_text("{}")
    events = tmp_path / "events"
    events.mkdir()

    def command(job, out, overwrite):
        return [sys.executable, str(script), str(out), job.name, str(job.seed), str(modes), str(events)]

    def set_modes(**m):
        modes.write_text(json.dumps({k.replace("__", "/"): v for k, v in m.items()}))

    class Fake:
        pass
    f = Fake()
    f.command, f.set_modes, f.events, f.out = command, set_modes, events, tmp_path / "runs"
    return f


def make_sweep(fake, jobs, **kw):
    return sweep.Sweep(jobs, out=fake.out, command=fake.command, verbose=False, **kw)


def statuses(results):
    return {(r["job"].name, r["job"].seed): r["status"] for r in results}


# --- jobs ----------------------------------------------------------------------------------------

def test_expand_jobs_and_seed_override(tmp_path):
    a = write_cfg(tmp_path / "a.yaml", "a", seeds=[0, 1, 2, 3, 4])
    b = write_cfg(tmp_path / "b.yaml", "b", seeds=[7])
    jobs = sweep.expand_jobs(sweep.load_configs([a, b]))
    assert [(j.name, j.seed) for j in jobs] == [("a", s) for s in range(5)] + [("b", 7)]
    assert jobs[0].config_path == a.resolve() and jobs[0].parent == "dqn_baseline" and jobs[0].group == "algo"
    jobs = sweep.expand_jobs(sweep.load_configs([a, b]), seeds=[1, 2])
    assert [(j.name, j.seed) for j in jobs] == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]
    cmd = sweep.train_command(jobs[0], tmp_path / "runs", overwrite=True)
    assert cmd[:3] == [sys.executable, "-m", "src.train"] and cmd[-2:] == ["--quiet", "--overwrite"]
    assert cmd[cmd.index("--seed") + 1] == "1" and cmd[cmd.index("--config") + 1] == str(a.resolve())


def test_duplicate_names_rejected(tmp_path):
    a = write_cfg(tmp_path / "a.yaml", "same")
    b = write_cfg(tmp_path / "b.yaml", "same")
    with pytest.raises(ValueError, match="share the name"):
        sweep.load_configs([a, b])


def test_repo_configs_expand_to_five_seeds():
    jobs = sweep.expand_jobs(sweep.load_configs(["configs/dqn_baseline.yaml", "configs/dqn_double.yaml",
                                                 "configs/dqn_dueling.yaml"]))
    assert len(jobs) == 15 and {j.seed for j in jobs} == {0, 1, 2, 3, 4}


# --- running / resume -------------------------------------------------------------------------

def test_run_skip_and_resume(fake, tmp_path):
    cfg = write_cfg(tmp_path / "a.yaml", "a", seeds=[0, 1, 2, 3])
    jobs = sweep.expand_jobs(sweep.load_configs([cfg]))
    fake.set_modes(a__1="diverged", a__2="failed", a__3="crash")
    res = make_sweep(fake, jobs, workers=4).run()
    assert statuses(res) == {("a", 0): "ok", ("a", 1): "diverged", ("a", 2): "failed", ("a", 3): "failed"}
    for s in range(4):
        assert (fake.out / "a" / f"seed{s}" / "sweep.log").read_text().startswith(f"fake trainer a seed{s}")
    assert not list((fake.out / "a").glob(".seed*.sweep.log"))
    # train.py's own failed summary is kept; the hard crash gets a sweep-written one with the log tail
    s2 = sweep.read_summary(fake.out / "a" / "seed2")
    assert s2["notes"] == "train.py failure"
    s3 = sweep.read_summary(fake.out / "a" / "seed3")
    assert s3["status"] == "failed" and s3["notes"].startswith("sweep: ")
    assert s3["run_id"] == "a_seed3" and s3["config_name"] == "a" and s3["seed"] == 3
    assert (s3["parent"], s3["group"], s3["change"]) == ("dqn_baseline", "algo", "x")
    assert "exit code 3" in s3["notes"] and "MemoryError: fake out of memory" in s3["notes"]

    # resume: ok and diverged are skipped, both failed runs rerun (now succeeding)
    fake.set_modes()
    res = make_sweep(fake, jobs, workers=4).run()
    assert statuses(res) == {("a", 0): "skipped", ("a", 1): "skipped", ("a", 2): "ok", ("a", 3): "ok"}
    s0 = sweep.read_summary(fake.out / "a" / "seed0")
    assert s0["attempt"] == 1 and s0["omp"] == "1" and s0["cwd"] == str(sweep.ROOT)
    assert sweep.read_summary(fake.out / "a" / "seed2")["attempt"] == 2

    # --overwrite reruns everything
    res = make_sweep(fake, jobs, workers=4, overwrite=True).run()
    assert set(statuses(res).values()) == {"ok"}
    assert sweep.read_summary(fake.out / "a" / "seed0")["attempt"] == 2


def test_exit_zero_without_summary_is_failed(fake, tmp_path):
    jobs = sweep.expand_jobs(sweep.load_configs([write_cfg(tmp_path / "a.yaml", "a", seeds=[0])]))
    fake.set_modes(a__0="exit0")
    assert statuses(make_sweep(fake, jobs).run()) == {("a", 0): "failed"}
    assert "no completed summary.json" in sweep.read_summary(fake.out / "a" / "seed0")["notes"]


def test_timeout_marks_failed(fake, tmp_path):
    jobs = sweep.expand_jobs(sweep.load_configs([write_cfg(tmp_path / "a.yaml", "a", seeds=[0])]))
    fake.set_modes(a__0="sleep:30")
    t0 = time.perf_counter()
    assert statuses(make_sweep(fake, jobs, timeout=1.0).run()) == {("a", 0): "failed"}
    assert time.perf_counter() - t0 < 15
    assert "timeout" in sweep.read_summary(fake.out / "a" / "seed0")["notes"]


def test_timeout_never_replaces_completed_summary(fake, tmp_path):
    jobs = sweep.expand_jobs(sweep.load_configs([write_cfg(tmp_path / "a.yaml", "a", seeds=[0])]))
    fake.set_modes(a__0="okthensleep:30")  # writes an ok summary, then hangs
    res = make_sweep(fake, jobs, timeout=1.5).run()
    assert statuses(res) == {("a", 0): "ok"} and res[0]["returncode"] != 0
    s = sweep.read_summary(fake.out / "a" / "seed0")
    assert s["status"] == "ok" and s["attempt"] == 1


def test_sweep_failed_summary_has_all_keys(tmp_path):
    from src.run_summary import SUMMARY_KEYS
    cfg = write_cfg(tmp_path / "a.yaml", "a", seeds=[4], train={"total_steps": 1234})
    job = sweep.expand_jobs(sweep.load_configs([cfg]))[0]
    sweep.write_failed_summary(job, tmp_path / "run", "boom", 1.5)
    s = sweep.read_summary(tmp_path / "run")
    assert list(s) == list(SUMMARY_KEYS)
    assert (s["run_id"], s["config_name"], s["seed"], s["status"], s["total_steps_planned"]) == \
        ("a_seed4", "a", 4, "failed", 1234)
    assert (s["parent"], s["group"], s["change"], s["algo"]) == ("dqn_baseline", "algo", "x", "dqn")
    assert s["git_commit"] and s["timestamp"] and s["notes"] == "sweep: boom" and s["wall_time_s"] == 1.5
    assert s["best_val_excess_return"] is None and s["final_train_sharpe"] is None and s["best_step"] is None


def test_concurrency_limit(fake, tmp_path):
    jobs = sweep.expand_jobs(sweep.load_configs([write_cfg(tmp_path / "a.yaml", "a", seeds=range(6))]))
    fake.set_modes(**{f"a__{s}": "sleep:0.6" for s in range(6)})
    make_sweep(fake, jobs, workers=2).run()
    spans = [json.loads(p.read_text()) for p in fake.events.iterdir()]
    assert len(spans) == 6
    points = sorted([(t0, 1) for t0, _ in spans] + [(t1, -1) for _, t1 in spans], key=lambda x: (x[0], x[1]))
    running = peak = 0
    for _, d in points:
        running += d
        peak = max(peak, running)
    assert peak == 2


def test_stop_terminates_running_children_and_keeps_completed(fake, tmp_path):
    jobs = sweep.expand_jobs(sweep.load_configs([write_cfg(tmp_path / "a.yaml", "a", seeds=range(4))]))
    fake.set_modes(a__1="sleep:60", a__2="sleep:60", a__3="sleep:60")
    sw = make_sweep(fake, jobs, workers=2)
    th = threading.Thread(target=sw.run)
    t0 = time.perf_counter()
    th.start()
    while len(sw._procs) < 2 or not (fake.out / "a" / "seed0" / "summary.json").exists():
        time.sleep(0.05)
        assert time.perf_counter() - t0 < 20
    time.sleep(0.3)  # seed 0 done; seeds 1 and 2 running, seed 3 queued
    sw.stop()
    th.join(timeout=20)
    assert not th.is_alive() and time.perf_counter() - t0 < 30
    st = statuses(sw.results)
    assert st[("a", 0)] == "ok" and st[("a", 1)] == st[("a", 2)] == "failed"
    assert st[("a", 3)] == "not started" and not (fake.out / "a" / "seed3").exists()
    assert sweep.read_summary(fake.out / "a" / "seed0")["status"] == "ok"
    assert "interrupted" in sweep.read_summary(fake.out / "a" / "seed1")["notes"]


# --- report ----------------------------------------------------------------------------------------

def summary(status, best_ex, final_ex, best_sh, final_sh, best_tr, final_tr, trades=(100, 200), short=(0.5, 0.25)):
    s = {"status": status}
    for p, ex, sh, tr, n, sv in (("best_", best_ex, best_sh, best_tr, trades[0], short[0]),
                                 ("final_", final_ex, final_sh, final_tr, trades[1], short[1])):
        s.update({f"{p}val_excess_return": ex, f"{p}val_sharpe": sh, f"{p}train_sharpe": tr,
                  f"{p}val_n_trades": n, f"{p}val_action_dist": None if ex is None else {"-1": sv, "0": 1 - sv}})
    return s


def test_report_aggregation(tmp_path):
    out = tmp_path / "runs"
    hand = {
        ("a", 0): {**summary("ok", 0.2, 0.1, 2.0, 1.0, 10.0, 12.0), "best_step": 290000},
        ("a", 1): summary("ok", 0.4, -0.1, 3.0, -1.0, 8.0, 11.0, trades=(300, 400), short=(0.7, 0.0)),
        ("a", 2): summary("diverged", 0.3, None, 1.0, None, 9.0, None, trades=(200, None)),
        ("a", 3): {"status": "failed", "notes": "boom"},
        ("b", 0): summary("ok", 0.0, 0.0, 0.0, 0.0, 1.0, 1.0),
    }
    for (name, seed), s in hand.items():
        d = out / name / f"seed{seed}"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(s))
    cfgs = [write_cfg(tmp_path / "a.yaml", "a", seeds=[0, 1, 2, 3, 4]), write_cfg(tmp_path / "b.yaml", "b", seeds=[0])]
    jobs = sweep.expand_jobs(sweep.load_configs(cfgs))
    runs = sweep.collect(jobs, out)
    assert runs["status"].tolist() == ["ok", "ok", "diverged", "failed", "missing", "ok"]
    r1 = runs.iloc[1]
    assert r1["best_val_short_share"] == 0.7 and r1["final_val_short_share"] == 0.0
    assert r1["best_sharpe_gap"] == pytest.approx(5.0) and r1["final_sharpe_gap"] == pytest.approx(12.0)

    agg = sweep.aggregate(runs)
    mean = agg[(agg.config_name == "a") & (agg.kind == "mean")].iloc[0]
    std = agg[(agg.config_name == "a") & (agg.kind == "std")].iloc[0]
    assert (mean.n_ok, mean.n_diverged, mean.n_failed, mean.n_missing, mean.n_runs) == (2, 1, 1, 1, 5)
    assert mean.best_val_excess_return == pytest.approx(0.3)          # over ok + diverged runs
    assert std.best_val_excess_return == pytest.approx(0.1)           # sample std of 0.2, 0.4, 0.3
    assert mean.final_val_excess_return == pytest.approx(0.0)         # diverged final (null) skipped
    assert std.final_val_excess_return == pytest.approx(math.sqrt(0.02))
    assert mean.best_val_n_trades == pytest.approx(200.0)
    assert mean.best_val_short_share == pytest.approx(0.5667, abs=1e-4)
    assert mean.best_train_sharpe == pytest.approx(9.0)
    assert mean.best_sharpe_gap == pytest.approx((8 + 5 + 8) / 3)
    assert mean.final_sharpe_gap == pytest.approx((11 + 12) / 2)
    b_std = agg[(agg.config_name == "b") & (agg.kind == "std")].iloc[0]
    assert math.isnan(b_std.best_val_excess_return)  # one seed: no std

    md = sweep.report_markdown(runs)
    assert "### a (ok 2 / diverged 1 / failed 1 / missing 1" in md
    assert "| val excess return | 0.300 ± 0.100 | 0.000 ± 0.141 |" in md
    assert "### b (ok 1" in md

    csv = tmp_path / "report" / "sweep.csv"
    sweep.report(jobs, out, csv)
    table = pd.read_csv(csv)
    assert table["kind"].tolist() == ["run"] * 6 + ["mean", "std", "mean", "std"]
    assert set(table.columns) >= {"config_name", "seed", "status", "best_val_excess_return", "n_ok"}
    # integer columns are written as integers
    raw = pd.read_csv(csv, dtype=str, keep_default_na=False)
    assert raw["seed"].tolist() == ["0", "1", "2", "3", "4", "0", "", "", "", ""]
    assert raw["best_step"].tolist()[:2] == ["290000", ""]
    assert raw["best_val_n_trades"].tolist()[:6] == ["100", "300", "200", "", "", "100"]
    assert raw.loc[raw.kind == "mean", "best_val_n_trades"].tolist() == ["200.0", "100.0"]
    assert raw.loc[raw.kind != "run", "n_ok"].tolist() == ["2", "2", "1", "1"]
    assert raw.loc[raw.kind == "run", "n_ok"].tolist() == [""] * 6


def test_report_only_cli_runs_nothing(tmp_path, monkeypatch, capsys):
    cfg = write_cfg(tmp_path / "a.yaml", "a", seeds=[0, 1])
    monkeypatch.setattr(sweep.Sweep, "run", lambda self: pytest.fail("report-only must not run jobs"))
    assert sweep.main(["--configs", str(cfg), "--out", str(tmp_path / "runs"), "--report-only",
                       "--summary-out", str(tmp_path / "r.csv")]) == 0
    assert "### a (ok 0 / diverged 0 / failed 0 / missing 2" in capsys.readouterr().out
    assert (tmp_path / "r.csv").exists()
