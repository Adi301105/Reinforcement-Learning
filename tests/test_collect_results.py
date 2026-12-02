"""scripts/collect_results.py on a synthetic runs tree (no training, no data)."""

import csv
import json
import statistics
import warnings

import pytest

from scripts import collect_results as cr
from src.run_summary import make_run_id, summary_template


def _summary(name, seed, parent=None, status="ok", fold=None, fold_set=None, best_ex=0.1, final_ex=0.0,
             best_sh=1.0, final_sh=0.5, final_train_sh=3.0, null_metrics=None, **extra):
    s = summary_template(
        run_id=make_run_id(name, seed, fold, fold_set), config_name=name, parent=parent, group="hparam",
        change=f"change of {name}", algo="dqn", seed=seed, status=status, notes="", fold=fold, fold_set=fold_set,
        val_excess_return=best_ex, val_sharpe=best_sh, val_action_dist={"-1": 0.25, "0": 0.75},
        best_val_excess_return=best_ex, best_val_sharpe=best_sh, best_val_n_trades=100,
        best_val_action_dist={"-1": 0.25, "0": 0.75}, best_train_sharpe=4.0,
        final_val_excess_return=final_ex, final_val_sharpe=final_sh, final_val_n_trades=200,
        final_val_action_dist={"-1": 0.5, "0": 0.5}, final_train_sharpe=final_train_sh, **extra)
    if null_metrics if null_metrics is not None else status == "failed":  # as src.sweep.write_failed_summary
        for k in list(s):
            if k.startswith(("val_", "best_", "final_")):
                s[k] = None
    return s


def _write(root, rel, obj):
    p = root / rel / "summary.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj))


@pytest.fixture
def runs(tmp_path):
    r = tmp_path / "runs"
    # single window: parent P (seeds 0, 1, 2, 4), child C (seeds 0, 1 ok; seed 2 failed but with metrics,
    # so only its status keeps it out; seed 3 has no parent pair; seed 4 diverged, in the stats and the delta)
    for seed, fx in zip((0, 1, 2, 4), (0.10, 0.20, 0.30, 0.40)):
        _write(r, f"P/seed{seed}", _summary("P", seed, final_ex=fx))
    _write(r, "C/seed0", _summary("C", 0, parent="P", final_ex=0.15))   # +0.05
    _write(r, "C/seed1", _summary("C", 1, parent="P", final_ex=0.10))   # -0.10
    _write(r, "C/seed2", _summary("C", 2, parent="P", status="failed", null_metrics=False, final_ex=5.0))
    _write(r, "C/seed3", _summary("C", 3, parent="P", final_ex=0.90))
    _write(r, "C/seed4", _summary("C", 4, parent="P", status="diverged", final_ex=0.70))   # +0.30
    # orphan: parent never ran
    _write(r, "O/seed0", _summary("O", 0, parent="missing_parent"))
    # walk-forward wf3: P and C on folds 1, 2 x seeds 0, 10 (seed 10 sorts after 2 numerically)
    for fold in (1, 2):
        for seed in (0, 10):
            base = 0.1 * fold + 0.01 * seed
            _write(r, f"wf3/fold{fold}/P/seed{seed}",
                   _summary("P", seed, fold=fold, fold_set="wf3", final_ex=base, final_sh=1.0))
            _write(r, f"wf3/fold{fold}/C/seed{seed}",
                   _summary("C", seed, parent="P", fold=fold, fold_set="wf3", final_ex=base + (0.02 if seed else -0.04),
                            final_sh=2.0))
    # an ensemble summary (src.ensemble_eval)
    _write(r, "wf3/fold1/C/ensemble_final", {
        "config_name": "C", "parent": "P", "fold": 1, "fold_set": "wf3", "members": [0, 10], "weights": "final",
        "status": "ok", "val_excess_return": 0.5, "val_action_dist": {"-1": 1.0}})
    return r


def _read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _run(runs, tmp_path, capsys=None):
    out, agg = tmp_path / "res" / "experiments.csv", tmp_path / "res" / "experiments_agg.csv"
    rc = cr.main(["--runs", str(runs), "--out", str(out), "--agg-out", str(agg)])
    return rc, out, agg


def test_log_columns_rows_and_failed_kept(runs, tmp_path):
    rc, out, _ = _run(runs, tmp_path)
    assert rc == 0
    header = out.read_text().splitlines()[0].split(",")
    assert header[:24] == list(cr.CONTRACT_COLUMNS)
    assert cr.CONTRACT_COLUMNS == (
        "run_id", "config_name", "parent", "group", "change", "algo", "seed", "git_commit", "timestamp", "device",
        "wall_time_s", "total_steps", "best_step", "val_portfolio_return", "val_market_return",
        "val_excess_return", "val_sharpe", "val_max_drawdown", "val_n_trades", "val_time_in_market",
        "val_action_dist", "train_last_return", "status", "notes")
    assert header[24:26] == ["run_kind", "path"]
    assert {"fold", "fold_set", "final_val_excess_return", "members", "weights"} <= set(header[26:])
    assert header.index("select_metric") < header.index("fold") < header.index("final_val_sharpe")  # SUMMARY_KEYS order
    assert header.index("members") < header.index("weights")  # unknown keys: alphabetical, after the known ones

    rows = _read_csv(out)
    assert len(rows) == len(list(runs.rglob("summary.json"))) == 19
    failed = [r for r in rows if r["status"] == "failed"]
    assert [(r["config_name"], r["seed"], r["final_val_excess_return"]) for r in failed] == [("C", "2", "5.0")]
    assert [(r["config_name"], r["seed"]) for r in rows if r["status"] == "diverged"] == [("C", "4")]
    ens = [r for r in rows if r["run_kind"] == "ensemble"]
    assert len(ens) == 1 and ens[0]["seed"] == "" and ens[0]["members"] == "[0,10]"
    # sorted: single-window (no fold_set) first, then by fold, config, kind, numeric seed
    assert [r["path"] for r in rows][:10] == [
        "C/seed0/summary.json", "C/seed1/summary.json", "C/seed2/summary.json", "C/seed3/summary.json",
        "C/seed4/summary.json", "O/seed0/summary.json", "P/seed0/summary.json", "P/seed1/summary.json",
        "P/seed2/summary.json", "P/seed4/summary.json"]
    assert [r["path"] for r in rows][10:14] == [
        "wf3/fold1/C/ensemble_final/summary.json", "wf3/fold1/C/seed0/summary.json",
        "wf3/fold1/C/seed10/summary.json", "wf3/fold1/P/seed0/summary.json"]
    r = next(r for r in rows if r["path"] == "C/seed0/summary.json")
    assert r["val_action_dist"] == '{"-1":0.25,"0":0.75}' and float(r["final_val_excess_return"]) == 0.15
    assert r["parent"] == "P" and r["fold"] == "" and r["notes"] == ""


def test_aggregate_stats_and_paired_deltas(runs, tmp_path):
    rc, _, agg_path = _run(runs, tmp_path)
    assert rc == 0
    agg = {(r["fold_set"], r["config_name"]): r for r in _read_csv(agg_path)}
    assert list(agg) == [("single", "C"), ("single", "O"), ("single", "P"), ("wf3", "C"), ("wf3", "P")]

    c = agg[("single", "C")]
    assert (c["n_runs"], c["n_ok"], c["n_failed"], c["n_diverged"]) == ("5", "3", "1", "1")
    # stats over the ok + diverged runs (src.sweep.COMPLETED): final excess 0.15, 0.10, 0.90, 0.70; not the failed 5.0
    assert float(c["final_val_excess_return_mean"]) == pytest.approx((0.15 + 0.10 + 0.90 + 0.70) / 4)
    assert float(c["final_val_excess_return_std"]) == pytest.approx(statistics.stdev([0.15, 0.10, 0.90, 0.70]))
    assert float(c["final_sharpe_gap_mean"]) == pytest.approx(2.5)
    assert float(c["final_val_n_trades_mean"]) == 200 and c["final_val_n_trades_std"] == "0.0"
    assert float(c["final_val_short_share_mean"]) == 0.5
    # paired on seeds 0, 1, 4 (seed 2 failed, seed 3 has no parent run): +0.05, -0.10, +0.30
    assert c["delta_final_val_excess_return_n_pairs"] == "3"
    assert float(c["delta_final_val_excess_return_mean"]) == pytest.approx((0.05 - 0.10 + 0.30) / 3)
    assert c["delta_final_val_excess_return_n_beat"] == "2"
    assert float(c["delta_best_val_excess_return_mean"]) == 0.0 and c["delta_best_val_excess_return_n_beat"] == "0"

    w = agg[("wf3", "C")]  # 4 (fold, seed) pairs: -0.04, +0.02, -0.04, +0.02; ensemble not counted
    assert (w["n_runs"], w["n_ok"]) == ("4", "4")
    assert w["delta_final_val_excess_return_n_pairs"] == "4"
    assert float(w["delta_final_val_excess_return_mean"]) == pytest.approx(-0.01)
    assert w["delta_final_val_excess_return_n_beat"] == "2"
    assert float(w["delta_final_val_sharpe_mean"]) == pytest.approx(1.0) and w["delta_final_val_sharpe_n_beat"] == "4"

    for key in (("single", "O"), ("single", "P")):  # missing parent / no parent -> empty deltas, no error
        assert agg[key]["delta_final_val_excess_return_mean"] == ""
        assert agg[key]["delta_final_val_excess_return_n_pairs"] == "0"
        assert agg[key]["delta_final_val_excess_return_n_beat"] == ""
    assert agg[("single", "O")]["parent"] == "missing_parent"


def test_markdown_printed(runs, tmp_path, capsys):
    _run(runs, tmp_path)
    out = capsys.readouterr().out
    assert "| single | C | P | 5 (3/1/1) |" in out
    assert "+0.083 (2/3)" in out  # Δ final excess (beat/pairs)


def test_deterministic(runs, tmp_path):
    _, out, agg = _run(runs, tmp_path)
    first = out.read_bytes(), agg.read_bytes()
    _, out, agg = _run(runs, tmp_path)
    assert (out.read_bytes(), agg.read_bytes()) == first


@pytest.mark.parametrize("bad", ["{not json", "[1, 2]", json.dumps({"status": "ok", "seed": 0}),
                                 json.dumps({"config_name": "X", "seed": 0, "status": "done"}),
                                 json.dumps({"config_name": "X", "seed": "0", "status": "ok"})])
def test_malformed_exits_nonzero_and_writes_nothing(runs, tmp_path, capsys, bad):
    _write(runs, "X/seed0", bad)
    _write(runs, "Y/seed0", "")
    rc, out, agg = _run(runs, tmp_path)
    assert rc == 1
    err = capsys.readouterr().err
    assert str(runs / "X/seed0/summary.json") in err and str(runs / "Y/seed0/summary.json") in err
    assert not out.exists() and not agg.exists()


def _final_summary(name, seed, final_train_ex=9.0):
    """The keys src.final.run_final_seed writes: no fold / fold_set / parent / val_*, plus train_end."""
    return {"run_id": f"{name}_final_seed{seed}", "config_name": name, "seed": seed, "status": "ok", "notes": "",
            "git_commit": "abc", "git_dirty": False, "allow_dirty": False, "timestamp": "2026-12-02T00:00:00+00:00",
            "device": "cpu", "wall_time_s": 1.0, "total_steps": 100, "total_steps_planned": 100,
            "train_start": "2025-08-17", "train_end": "2026-08-17", "n_train_candles": 8760, "n_episodes": 1,
            "train_last_return": 0.1, "normalizer_sha256": "x", "model_final_sha256": "y",
            "final_train_excess_return": final_train_ex, "final_train_sharpe": 99.0}


def test_final_runs_logged_but_not_aggregated(runs, tmp_path):
    _, _, agg_path = _run(runs, tmp_path)
    before = _read_csv(agg_path)
    # same config name and seeds as single-window runs C/seed0 and C/seed4: would collide if pooled
    _write(runs, "final/C/seed0", _final_summary("C", 0))
    _write(runs, "final/C/seed4", _final_summary("C", 4))
    rc, out, agg_path = _run(runs, tmp_path)
    assert rc == 0
    rows = _read_csv(out)
    assert len(rows) == 21
    finals = [r for r in rows if r["run_kind"] == "final"]
    assert [(r["path"], r["seed"], r["train_end"]) for r in finals] == [
        ("final/C/seed0/summary.json", "0", "2026-08-17"), ("final/C/seed4/summary.json", "4", "2026-08-17")]
    assert _read_csv(agg_path) == before  # n_runs, means and deltas of ("single", "C") unchanged


def test_run_kind_uses_summary_fields_not_path():
    assert cr.run_kind(_final_summary("C", 0)) == "final"
    assert cr.run_kind({"config_name": "C", "seed": 0, "status": "ok"}) == "seed"
    assert cr.run_kind({"config_name": "C", "members": [0], "status": "ok", "train_end": "x"}) == "ensemble"


def test_conflicting_parent_exits_nonzero_and_writes_nothing(runs, tmp_path, capsys):
    _write(runs, "C/seed5", _summary("C", 5, parent="O"))  # the other C runs say parent P
    rc, out, agg = _run(runs, tmp_path)
    assert rc == 1
    err = capsys.readouterr().err
    assert "single / C: runs disagree on parent: ['O', 'P']" in err and "C/seed5/summary.json" in err
    assert not out.exists() and not agg.exists()


def test_duplicate_run_exits_nonzero_and_writes_nothing(runs, tmp_path, capsys):
    _write(runs, "copy/wf3/fold2/C/seed10", _summary("C", 10, parent="P", fold=2, fold_set="wf3"))
    rc, out, agg = _run(runs, tmp_path)
    assert rc == 1
    err = capsys.readouterr().err
    assert ("wf3 / C fold 2 seed 10: 2 runs (copy/wf3/fold2/C/seed10/summary.json, "
            "wf3/fold2/C/seed10/summary.json)") in err
    assert not out.exists() and not agg.exists()


def test_fold_is_numeric_and_no_warnings(runs):
    df = cr.seed_runs(cr.read_summaries(runs))
    assert df["fold"].dtype == float
    assert df["fold"].isna().sum() == 10 and set(df["fold"].dropna()) == {1.0, 2.0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cr.aggregate(df)
