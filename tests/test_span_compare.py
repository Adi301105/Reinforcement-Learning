"""W8 common-span comparison (src.span_compare): the cut on hand-built histories, identity at the own
start, and an end-to-end run on tiny synthetic fold runs (parent without window, child windows=4).
W9 report (--report w9): verdict rule, train − val gap from summary.json, equal-span check, no dose
response; --no-dose-response for the W8 report.
W10 report (--report w10 --pairs CHILD:PARENT ...): verdict rule (better / worse / inconclusive /
undecided, ties), per-feature-set and overall verdicts, controls, candidacy bar, common val span, and an
end-to-end run on tiny fold runs with two parents, a control and a synthetic `time` feature set.
W11 report (--report w11 --pairs CHILD:PARENT ...): the factor is env.reward (FACTORS); per-reward and
overall verdicts, strict candidacy (better AND the always-flat bar), the reported short share / trades /
max drawdown (equal to summary.json's), the CSV, the CLI; end-to-end on tiny fold runs with two rewards
and a control."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

from src import ensemble_eval, folds, span_compare as sc, train
from src.metrics import compute_metrics
from tests.test_walkforward import long_loader, tiny_cfg, tiny_fold_set  # noqa: F401 (fixture)


def hand_history():
    """6 hourly rows; row 0 is the reset row (flat)."""
    return pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=6, freq="h"),
        "position": [0.0, 1.0, 1.0, -1.0, -1.0, 0.0],
        "portfolio_valuation": [1000.0, 1010.0, 1030.0, 1000.0, 990.0, 1020.0],
        "data_close": [100.0, 101.0, 103.0, 100.0, 101.0, 98.0],
    })


def test_cut_hand_checked():
    h = hand_history()
    cut = sc.cut_history(h, "2026-01-01 02:00")
    assert len(cut) == 4 and list(cut.index) == [0, 1, 2, 3]
    assert cut["date"].iloc[0] == pd.Timestamp("2026-01-01 02:00")
    m = compute_metrics(cut)
    assert m["portfolio_return"] == pytest.approx(1020 / 1030 - 1)
    assert m["market_return"] == pytest.approx(98 / 103 - 1)
    assert m["excess_return"] == pytest.approx((1020 / 1030 - 1) - (98 / 103 - 1))
    # positions of the kept rows: 1 (held at the span start), -1, -1, 0 -> 2 trades (the entry into 1
    # happened before the span and is not counted)
    assert m["n_trades"] == 2
    assert m["time_in_market"] == pytest.approx(2 / 3)
    assert m["max_drawdown"] == pytest.approx(1 - 990 / 1030)   # peak restarts at the span start
    lr = np.diff(np.log([1030.0, 1000.0, 990.0, 1020.0]))
    assert m["sharpe"] == pytest.approx(lr.mean() / lr.std(ddof=1) * math.sqrt(8760))
    assert compute_metrics(h)["n_trades"] == 3  # uncut: 0->1, 1->-1, -1->0


def test_cut_at_own_start_is_identity_and_bad_start_raises():
    h = hand_history()
    pd.testing.assert_frame_equal(sc.cut_history(h, h["date"].iloc[0]), h)
    assert sc.span_metrics(h, h["date"].iloc[0]) == compute_metrics(h)
    with pytest.raises(ValueError, match="not a date"):
        sc.cut_history(h, "2026-01-01 02:30")


def test_end_to_end_tiny_folds(long_loader, tmp_path):  # noqa: F811
    root = tmp_path / "wft"
    fs = tiny_fold_set()
    parent, child = tiny_cfg("par"), tiny_cfg("win")
    child["env"]["windows"] = 4
    child["parent"] = "par"
    for k in (1, 2):
        for cfg in (parent, child):
            for seed in (0, 1):
                assert train.run(folds.derive_fold_config(cfg, fs, k), seed, out=root / f"fold{k}",
                                 verbose=False)["status"] == "ok"
            ensemble_eval.evaluate_config(root / f"fold{k}" / cfg["name"], "final", verbose=False,
                                          seeds=[0, 1], mode="vote")
    # one ensemble history removed: it is replayed and still verified
    (root / "fold2" / "par" / "ensemble_final_vote_s0-1" / "val_history.pkl").unlink()

    h = sc.Histories(root)
    # sanity: the parent cut at its own first timestamp reproduces the stored summary metrics exactly
    for k in (1, 2):
        for seed in (0, 1):
            hist = h.single(k, "par", seed)
            s = json.loads((root / f"fold{k}" / "par" / f"seed{seed}" / "summary.json").read_text())
            m = sc.span_metrics(hist, sc.first_date(hist))
            assert all(m[x] == s[f"final_val_{x}"] for x in sc.SCORED)

    res = sc.compare(h, "win", "par", seeds=(0, 1), sets=((0, 1),))
    spans = res["spans"].set_index("fold")
    for k, (vs, _) in zip((1, 2), fs["folds"]):
        start = vs.tz_localize(None) + pd.Timedelta(hours=3)      # windows 4 -> index 3
        assert spans.loc[k, "start_a"] == start and spans.loc[k, "span_start"] == start
        assert spans.loc[k, "start_b"] == vs.tz_localize(None)
    singles = res["singles"]
    common = singles[singles["cut"] == "common"].set_index(["fold", "seed", "config"])
    uncut = singles[singles["cut"] == "uncut"].set_index(["fold", "seed", "config"])
    # the child is already on the common span; the parent's market now equals the child's
    for k in (1, 2):
        assert common.loc[(k, 0, "win"), "excess_return"] == uncut.loc[(k, 0, "win"), "excess_return"]
        assert common.loc[(k, 0, "par"), "market_return"] == pytest.approx(common.loc[(k, 0, "win"), "market_return"],
                                                                         rel=1e-12)
        assert common.loc[(k, 0, "par"), "market_return"] != uncut.loc[(k, 0, "par"), "market_return"]
        assert spans.loc[k, "always_flat"] == -common.loc[(k, 0, "win"), "market_return"]
    c = sc.criteria(res)
    assert c["pairs"] == 4 and c["pairs_skipped"] == 0 and 0 <= c["a_wins"] <= 4
    assert c["ensembles"]["vote"]["n"] == 1 and res["warnings"] == []
    rows = len(h.single(1, "win", 0))
    assert spans.loc[1, "scored_hours"] == rows and spans.loc[1, "steps"] == rows - 1  # 240 - 3 rows
    assert rows == 240 - 3

    # a diverged child run is skipped and reported; a set with no ensemble / members outside --seeds warns
    sdir = root / "fold2" / "win" / "seed1"
    summary = json.loads((sdir / "summary.json").read_text())
    (sdir / "summary.json").write_text(json.dumps({**summary, "status": "diverged"}))
    md, csv, results = sc.build(root, "par", ["win"], seeds=(0, 1), sets=((0, 1), (2, 3)))
    res = results[0][1]
    c = sc.criteria(res)
    assert (c["pairs"], c["pairs_expected"], c["pairs_skipped"]) == (3, 4, 1)
    assert c["ensembles"]["vote"]["n"] == 1
    w = "\n".join(res["warnings"])
    assert f"skipped run {sdir}: status 'diverged'" in w
    assert "vote criterion uses only 1 of 2 ensemble sets" in w and "s2-3" in w
    assert "members outside --seeds (2-3)" in w
    assert "(3 of 4 pairs, 1 skipped" in md and "### Warnings" in md
    assert "Scored hours (= history rows)" in md and len(csv) > 0


# --- W9 report / dose-response option -------------------------------------------------------------

def _crit(a_gap, b_gap, wins, pairs, a_mean, b_mean, vote_wins, vote_n, expected=45):
    return {"a_gap": a_gap, "b_gap": b_gap, "a_wins": wins, "pairs": pairs, "pairs_expected": expected,
            "a_mean": a_mean, "b_mean": b_mean, "ensembles": {"vote": {"a_higher": vote_wins, "n": vote_n}}}


@pytest.mark.parametrize("c, verdict", [
    (_crit(5.0, 6.0, 23, 45, 0.02, 0.01, 3, 4), "supported"),
    (_crit(5.0, 6.0, 22, 45, 0.02, 0.01, 4, 4), "memorisation only"),   # 22 < 23 pairs
    (_crit(5.0, 6.0, 30, 45, 0.01, 0.02, 4, 4), "memorisation only"),   # wins but lower mean
    (_crit(5.0, 6.0, 30, 45, 0.02, 0.01, 2, 4), "memorisation only"),   # 2 of 4 vote sets
    (_crit(6.0, 6.0, 30, 45, 0.02, 0.01, 4, 4), "rejected"),            # gap not lower
    (_crit(7.0, 6.0, 10, 45, 0.00, 0.01, 0, 4), "rejected"),
    (_crit(5.0, 6.0, 23, 44, 0.02, 0.01, 3, 4), "undecided (incomplete)"),   # a pair missing
    (_crit(5.0, 6.0, 23, 45, 0.02, 0.01, 3, 3), "undecided (incomplete)"),   # a vote set missing
    (_crit(float("nan"), 6.0, 23, 45, 0.02, 0.01, 3, 4), "undecided (incomplete)"),   # a train Sharpe missing
])
def test_w9_verdict_rule(c, verdict):
    v = sc.w9_verdict(c, 4)
    assert v["verdict"] == verdict and v["need_wins"] == c["pairs"] // 2 + 1 and v["need_sets"] == 3
    if c["pairs"] == 45:
        assert v["need_wins"] == 23


@pytest.fixture
def w9_root(long_loader, tmp_path):  # noqa: F811
    """Tiny fold runs: parent, a dropout child (same span), a windowed child; vote ensembles s0-1."""
    root = tmp_path / "wft"
    fs = tiny_fold_set()
    parent, child, win = tiny_cfg("par"), tiny_cfg("drop"), tiny_cfg("win")
    child["agent"]["dropout"] = 0.2
    win["env"]["windows"] = 4
    for k in (1, 2):
        for cfg in (parent, child, win):
            for seed in (0, 1):
                assert train.run(folds.derive_fold_config(cfg, fs, k), seed, out=root / f"fold{k}",
                                 verbose=False)["status"] == "ok"
            ensemble_eval.evaluate_config(root / f"fold{k}" / cfg["name"], "final", verbose=False,
                                          seeds=[0, 1], mode="vote")
    return root


def test_w9_report_end_to_end(w9_root):
    root = w9_root
    md, csv, results = sc.build(root, "par", ["drop", "win"][:1], seeds=(0, 1), sets=((0, 1),), report="w9")
    assert len(results) == 1 and "Dose response" not in md
    res = results[0][1]
    singles = res["singles"]
    # gap / train Sharpe come from summary.json; the val Sharpe in the gap is the verified replayed one
    for _, r in singles.iterrows():
        s = json.loads((root / f"fold{r['fold']}" / r["config"] / f"seed{r['seed']}" / "summary.json").read_text())
        assert r["final_train_sharpe"] == s["final_train_sharpe"]
        assert r["train_val_gap"] == s["final_train_sharpe"] - s["final_val_sharpe"]
        assert r["sharpe"] == s["final_val_sharpe"]
    # equal spans: the cut is the identity
    common = singles[singles["cut"] == "common"].drop(columns="cut").reset_index(drop=True)
    uncut = singles[singles["cut"] == "uncut"].drop(columns="cut").reset_index(drop=True)
    pd.testing.assert_frame_equal(common, uncut)
    assert (res["spans"]["start_a"] == res["spans"]["start_b"]).all()
    c = sc.criteria(res)
    for key, cfg in (("a", "drop"), ("b", "par")):
        own = common[common["config"] == cfg]
        assert c[f"{key}_gap"] == pytest.approx(own["train_val_gap"].mean(), rel=1e-12)
        assert c[f"{key}_gap_std"] == pytest.approx(own["train_val_gap"].std(ddof=1), rel=1e-12)
        assert c[f"{key}_train_sharpe"] == pytest.approx(own["final_train_sharpe"].mean(), rel=1e-12)
    v = sc.w9_verdict(c, 1)
    assert v["complete"] and v["verdict"] in ("supported", "memorisation only", "rejected")
    assert "# W9 regularisation vs memorisation" in md and "W8" not in md
    assert "train − val Sharpe gap" in md and "mean final train Sharpe" in md
    assert f"**Verdict: {v['verdict']}**" in md and "W9 overall" in md
    assert "Mean final val n_trades" in md and "| vote | s0-1 |" in md
    assert {"final_train_sharpe", "train_val_gap"} <= set(csv.columns)


def test_w9_report_rejects_unequal_spans_and_w8_default_unchanged(w9_root):
    root = w9_root
    with pytest.raises(ValueError, match="equal val spans"):
        sc.build(root, "par", ["win"], seeds=(0, 1), sets=((0, 1),), report="w9")
    with pytest.raises(ValueError, match="unknown report"):
        sc.build(root, "par", ["win"], seeds=(0, 1), sets=((0, 1),), report="w12")
    # W8 default: dose response with 2 children, no W9 columns; --no-dose-response drops only that section
    md, csv, results = sc.build(root, "par", ["drop", "win"], seeds=(0, 1), sets=((0, 1),))
    assert [t for t, _ in results][-1] == "Dose response (win vs drop)" and len(results) == 3
    assert "train_val_gap" not in csv.columns and "Verdict" not in md
    md2, csv2, results2 = sc.build(root, "par", ["drop", "win"], seeds=(0, 1), sets=((0, 1),), dose_response=False)
    assert len(results2) == 2 and "Dose response" not in md2
    assert md2 + "\n" == md[:md.index("## Dose response")]  # the same report without its last section
    pd.testing.assert_frame_equal(csv2, csv[csv["comparison"] != "win vs drop"].reset_index(drop=True))


def test_cli_report_and_dose_options(w9_root, tmp_path, capsys):
    out = tmp_path / "w9.md"
    assert sc.main(["--root", str(w9_root), "--parent", "par", "--children", "drop", "--seeds", "0", "1",
                    "--report", "w9", "--out", str(out)]) == 0
    assert out.read_text().startswith("# W9 regularisation vs memorisation")
    assert sc.main(["--root", str(w9_root), "--parent", "par", "--children", "drop", "win", "--seeds", "0", "1",
                    "--no-dose-response"]) == 0
    assert "Dose response" not in capsys.readouterr().out


# --- W10 report ---------------------------------------------------------------------------------

def _c10(a_wins, b_wins, pairs, a_mean, b_mean, a_sets, b_sets, n_sets=4, expected=45):
    return {"a_wins": a_wins, "b_wins": b_wins, "pairs": pairs, "pairs_expected": expected, "a_mean": a_mean,
            "b_mean": b_mean, "ensembles": {"vote": {"a_higher": a_sets, "b_higher": b_sets, "n": n_sets}}}


@pytest.mark.parametrize("c, verdict", [
    (_c10(23, 22, 45, 0.02, 0.01, 3, 1), "better"),
    (_c10(45, 0, 45, 0.02, 0.01, 4, 0), "better"),
    (_c10(22, 23, 45, 0.01, 0.02, 1, 3), "worse"),
    (_c10(10, 35, 45, 0.01, 0.02, 0, 4), "worse"),
    (_c10(22, 22, 45, 0.02, 0.01, 4, 0), "inconclusive"),   # 1 tie: 22 wins are not a majority of 45
    (_c10(30, 15, 45, 0.01, 0.02, 4, 0), "inconclusive"),   # wins but a lower mean
    (_c10(30, 15, 45, 0.02, 0.01, 2, 2), "inconclusive"),   # 2 of 4 vote sets
    (_c10(15, 30, 45, 0.01, 0.02, 2, 1), "inconclusive"),   # parent wins pairs but not 3 vote sets
    (_c10(0, 0, 45, 0.01, 0.01, 0, 0), "inconclusive"),     # all ties (identical runs): neither side
    (_c10(23, 22, 44, 0.02, 0.01, 3, 1), "undecided (incomplete)"),   # a pair missing
    (_c10(23, 22, 45, 0.02, 0.01, 3, 0, n_sets=3), "undecided (incomplete)"),   # a vote set missing
    (_c10(10, 35, 45, 0.01, 0.02, 0, 3, n_sets=3), "undecided (incomplete)"),   # incomplete even if "worse"
])
def test_w10_verdict_rule(c, verdict):
    v = sc.w10_verdict(c, 4)
    assert v["verdict"] == verdict and v["need_sets"] == 3
    if c["pairs"] == 45:
        assert v["need_wins"] == 23


def _comp(child, parent, cfs, pfs, verdict):
    return {"child": child, "parent": parent, "child_factor": cfs, "parent_factor": pfs, "verdict": verdict}


def test_w10_feature_set_and_overall_verdicts():
    comps = [
        _comp("clip", "base", "default", "default", "worse"),        # control: excluded even if worse
        _comp("rv", "clip", "returns_vol", "default", "better"),
        _comp("tech", "clip", "technical", "default", "better"),
        _comp("time", "clip", "time", "default", "inconclusive"),
        _comp("drop", "clip", "default", "default", "better"),       # control
        _comp("drop_rv", "drop", "returns_vol", "default", "inconclusive"),
        _comp("drop_tech", "drop", "technical", "default", "worse"),
        _comp("drop_time", "drop", "time", "default", "inconclusive"),
    ]
    assert [sc.is_control(c) for c in comps] == [True, False, False, False, True, False, False, False]
    fsv = sc.factor_verdicts(comps)
    assert list(fsv) == ["returns_vol", "technical", "time"]
    assert [c["child"] for c in fsv["returns_vol"]["comparisons"]] == ["rv", "drop_rv"]
    assert {k: d["verdict"] for k, d in fsv.items()} == {
        "returns_vol": "supported", "technical": "not supported", "time": "not supported"}
    assert sc.w10_overall(fsv) == "supported"
    # none supported -> not supported; an undecided comparison (and no worse) -> undecided
    comps[1]["verdict"] = "inconclusive"
    assert sc.w10_overall(sc.factor_verdicts(comps)) == "not supported"
    comps[3]["verdict"] = "undecided (incomplete)"
    fsv = sc.factor_verdicts(comps)
    assert fsv["time"]["verdict"] == "undecided (incomplete)" and sc.w10_overall(fsv) == "undecided (incomplete)"
    comps[7]["verdict"] = "worse"   # worse settles it even with an undecided comparison
    assert sc.factor_verdicts(comps)["time"]["verdict"] == "not supported"
    comps[3]["verdict"], comps[7]["verdict"] = "better", "undecided (incomplete)"   # better + undecided
    assert sc.factor_verdicts(comps)["time"]["verdict"] == "undecided (incomplete)"
    assert sc.factor_verdicts(comps[:1] + comps[4:5]) == {}   # only controls
    assert sc.w10_overall({}) == "not supported"


def test_w10_flat_bar_and_common_val_span():
    spans = pd.DataFrame({"fold": [1, 2], "span_start": [pd.Timestamp("2026-01-01")] * 2,
                          "scored_hours": [100, 100], "always_flat": [0.01, 0.03]})   # fold mean 0.02
    res = {"spans": spans, "sets": ((0,), (1,), (2,), (3,))}
    rows = [{"a": x} for x in (0.03, 0.02, 0.05, 0.01)]   # 0.02 is a tie: not beating
    c = {"ensembles": {"vote": {"rows": rows}}}
    b = sc.flat_bar(res, c)
    assert b["flat"] == pytest.approx(0.02) and (b["beats"], b["n"], b["need"], b["met"]) == (2, 4, 3, False)
    rows[1]["a"] = 0.021
    assert sc.flat_bar(res, c)["met"]
    rows[3]["a"] = math.nan   # a missing set: incomplete, never met
    b = sc.flat_bar(res, c)
    assert (b["n"], b["complete"], b["met"]) == (3, False, False)

    other = spans.copy()
    sc.check_common_val_span([("x", {"a": "x", "b": "p", "spans": spans}), ("y", {"a": "y", "b": "p", "spans": other})])
    other.loc[1, "scored_hours"] = 99
    with pytest.raises(ValueError, match="same val span"):
        sc.check_common_val_span([("x", {"a": "x", "b": "p", "spans": spans}),
                                  ("y", {"a": "y", "b": "p", "spans": other})])
    late = spans.copy()
    late.loc[0, "span_start"] = pd.Timestamp("2026-01-01 03:00")
    with pytest.raises(ValueError, match="fold1"):
        sc.check_common_val_span([("x", {"a": "x", "b": "p", "spans": spans}), ("y", {"a": "y", "b": "p", "spans": late})])
    missing = spans.copy()
    missing["span_start"] = [None, pd.Timestamp("2026-01-01")]   # a fold without data is skipped
    sc.check_common_val_span([("x", {"a": "x", "b": "p", "spans": spans}), ("y", {"a": "y", "b": "p", "spans": missing})])


def test_w10_config_feature_set(tmp_path):
    for k, fs in ((1, "time"), (2, None)):
        d = tmp_path / f"fold{k}" / "cfg" / "seed0"
        d.mkdir(parents=True)
        data = {"train_start": "x"} if fs is None else {"feature_set": fs}
        (d / "config.yaml").write_text(yaml.safe_dump({"data": data}))
    assert sc.config_feature_set(tmp_path, "cfg", [1], [0, 1]) == "time"
    assert sc.config_feature_set(tmp_path, "cfg", [2], [0]) == "default"   # absent = default
    with pytest.raises(ValueError, match="one data.feature_set"):
        sc.config_feature_set(tmp_path, "cfg", [1, 2], [0])
    with pytest.raises(ValueError, match="no config.yaml"):
        sc.config_feature_set(tmp_path, "nope", [1, 2], [0])


@pytest.fixture
def w10_root(long_loader, tmp_path):  # noqa: F811
    """Tiny fold runs, two parents: par (default) -> ctl (dropout, control), tm (time); ctl -> tmd (time +
    dropout). Vote ensembles s0-1."""
    root = tmp_path / "wft"
    fs = tiny_fold_set()
    par, ctl, tm, tmd = (tiny_cfg(n) for n in ("par", "ctl", "tm", "tmd"))
    ctl["agent"]["dropout"] = tmd["agent"]["dropout"] = 0.2
    tm["data"]["feature_set"] = tmd["data"]["feature_set"] = "time"
    for k in (1, 2):
        for cfg in (par, ctl, tm, tmd):
            for seed in (0, 1):
                assert train.run(folds.derive_fold_config(cfg, fs, k), seed, out=root / f"fold{k}",
                                 verbose=False)["status"] == "ok"
            ensemble_eval.evaluate_config(root / f"fold{k}" / cfg["name"], "final", verbose=False,
                                          seeds=[0, 1], mode="vote")
    return root


W10_PAIRS = [("ctl", "par"), ("tm", "par"), ("tmd", "ctl")]


def test_w10_report_end_to_end(w10_root):
    root = w10_root
    md, csv, results = sc.build(root, None, None, seeds=(0, 1), sets=((0, 1),), report="w10", pairs=W10_PAIRS)
    assert [t for t, _ in results] == ["ctl vs par", "tm vs par", "tmd vs ctl"]
    res = {t: r for t, r in results}
    assert (res["ctl vs par"]["a_factor"], res["ctl vs par"]["b_factor"]) == ("default", "default")
    assert (res["tm vs par"]["a_factor"], res["tmd vs ctl"]["a_factor"], res["tmd vs ctl"]["b_factor"]) == ("time", "time", "default")
    # the time feature set really changed the observation (9 features + 2) and the span did not move
    assert sc.Histories(root).single(1, "tm", 0) is not None
    starts = {r["spans"]["span_start"].iloc[0] for r in res.values()}
    assert len(starts) == 1
    verdicts = {}
    for t, r in results:
        c = sc.criteria(r)
        assert c["pairs"] == 4 and c["a_wins"] + c["b_wins"] <= 4
        v = sc.w10_verdict(c, 1)
        assert v["complete"] and v["verdict"] in ("better", "worse", "inconclusive")
        assert v["need_wins"] == 3 and v["need_sets"] == 1
        verdicts[t] = v["verdict"]
        assert f"**Verdict: {v['verdict']}**" in md
    comps = [{"child": r["a"], "parent": r["b"], "child_factor": r["a_factor"], "parent_factor": r["b_factor"],
              "verdict": verdicts[t]} for t, r in results]
    fsv = sc.factor_verdicts(comps)
    assert list(fsv) == ["time"] and len(fsv["time"]["comparisons"]) == 2   # the control is excluded
    assert f"| `time` | `tm` vs `par`: {verdicts['tm vs par']}; `tmd` vs `ctl`: {verdicts['tmd vs ctl']} | " \
           f"{fsv['time']['verdict']} |" in md
    assert f"W10 overall (supported if at least one feature set is supported): **{sc.w10_overall(fsv)}**" in md
    # summary first, then details; control marked; per-fold singles and vote ensembles; candidacy bar
    assert md.startswith("# W10 compact feature sets") and md.index("Per feature set") < md.index("## `ctl` (A, child) vs `par` (B, parent)")
    assert "control (both `default`)" in md and "not part of the W10 verdict" in md
    assert "feature set `time` (parent `default`)" in md
    assert "Candidacy bar" in md and "| `tm` | `time` |" in md and "| `ctl` | `default` |" not in md
    assert "A single-seed excess mean ± std (n)" in md and "Vote ensembles per fold" in md
    assert "Reported, not criteria" in md and "Parent against the child" in md and "W9" not in md
    # the per-fold single-seed mean in the details equals the seeds' stored final val excess
    s = json.loads((root / "fold1" / "tm" / "seed0" / "summary.json").read_text())
    s1 = json.loads((root / "fold1" / "tm" / "seed1" / "summary.json").read_text())
    m = (s["final_val_excess_return"] + s1["final_val_excess_return"]) / 2
    assert sc._pct(m) in md
    # tidy CSV: common cut only, with role / feature set / control
    assert "cut" not in csv.columns and {"role", "feature_set", "control"} <= set(csv.columns)
    sub = csv[csv["comparison"] == "tmd vs ctl"]
    assert set(zip(sub["config"], sub["role"], sub["feature_set"])) == {("tmd", "child", "time"),
                                                                       ("ctl", "parent", "default")}
    assert not sub["control"].any() and csv[csv["comparison"] == "ctl vs par"]["control"].all()
    assert len(csv[csv["kind"] == "single"]) == 3 * 2 * 2 * 2   # comparisons x configs x folds x seeds
    with pytest.raises(ValueError, match="pairs"):
        sc.build(root, "par", ["ctl"], seeds=(0, 1), sets=((0, 1),), report="w10")
    with pytest.raises(ValueError, match="pairs"):
        sc.build(root, "par", ["ctl"], seeds=(0, 1), sets=((0, 1),), report="w9", pairs=W10_PAIRS)


def test_w10_incomplete_and_cli(w10_root, tmp_path, capsys):
    root = w10_root
    sdir = root / "fold2" / "tm" / "seed1"
    summary = json.loads((sdir / "summary.json").read_text())
    (sdir / "summary.json").write_text(json.dumps({**summary, "status": "diverged"}))
    md, _, results = sc.build(root, None, None, seeds=(0, 1), sets=((0, 1),), report="w10", pairs=W10_PAIRS)
    c = sc.criteria(dict(results)["tm vs par"])
    assert sc.w10_verdict(c, 1)["verdict"] == "undecided (incomplete)"
    assert "| `tm` | `par` |" in md and "undecided (incomplete)" in md and "### Warnings" in md
    out, csv = tmp_path / "w10.md", tmp_path / "w10.csv"
    args = ["--root", str(root), "--seeds", "0", "1", "--report", "w10", "--out", str(out), "--csv", str(csv),
            "--pairs"] + [f"{a}:{b}" for a, b in W10_PAIRS]
    assert sc.main(args) == 0
    assert out.read_text().startswith("# W10 compact feature sets") and len(pd.read_csv(csv)) > 0
    for bad in (["--report", "w10"],                                        # no --pairs
                ["--report", "w10", "--pairs", "tm"],                      # not CHILD:PARENT
                ["--report", "w10", "--pairs", "tm:par", "--parent", "par"],
                ["--pairs", "tm:par", "--parent", "par", "--children", "tm"],   # --pairs without w10
                ["--report", "w9", "--children", "ctl"]):                   # w9 still needs --parent
        with pytest.raises(SystemExit):
            sc.main(["--root", str(root), "--seeds", "0", "1"] + bad)
    capsys.readouterr()


# --- W11 report -------------------------------------------------------------------------------

def test_w11_short_share():
    assert sc.short_share({"-1": 0.4, "0": 0.1, "0.5": 0.2, "2": 0.3}) == pytest.approx(0.4)
    assert sc.short_share({"-1": 0.25, "-0.5": 0.25, "1": 0.5}) == pytest.approx(0.5)
    assert sc.short_share({"0": 1.0}) == 0.0 and sc.short_share({}) == 0.0


def _rc(child, parent, cr, pr, verdict, vote_a, flat=(0.01, 0.03)):
    """A W11 comparison whose vote rows have fold-mean excess vote_a; always-flat fold mean = mean(flat)."""
    spans = pd.DataFrame({"fold": [1, 2], "span_start": [pd.Timestamp("2026-01-01")] * 2,
                          "scored_hours": [100, 100], "always_flat": list(flat)})
    res = {"spans": spans, "sets": tuple((i,) for i in range(len(vote_a)))}
    return {"child": child, "parent": parent, "child_factor": cr, "parent_factor": pr, "verdict": verdict,
            "res": res, "c": {"ensembles": {"vote": {"rows": [{"a": x} for x in vote_a]}}}}


def test_w11_reward_verdicts_and_candidacy():
    good = (0.03, 0.05, 0.021, 0.0)            # 3 of 4 beat the always-flat fold mean 0.02
    comps = [_rc("rex", "par", "excess_log_return", "log_return", "better", good),
             _rc("rtr", "par", "log_return_trade_penalty", "log_return", "better", (0.03, 0.02, 0.0, 0.05)),
             _rc("rdd", "par", "log_return_drawdown_penalty", "log_return", "inconclusive", good),
             _rc("ctl", "par", "log_return", "log_return", "better", good)]   # control
    rv = sc.factor_verdicts(comps)
    assert {r: d["verdict"] for r, d in rv.items()} == {
        "excess_log_return": "supported", "log_return_trade_penalty": "supported",
        "log_return_drawdown_penalty": "not supported"}
    assert sc.w10_overall(rv) == "supported"
    cands = [sc.w11_candidate(c) for c in comps]
    assert [(x["beats"], x["met"], x["candidate"]) for x in cands] == [
        (3, True, True),      # better and bar met
        (2, False, False),    # better, but 0.02 ties always-flat: only 2 of 4
        (3, True, False),     # bar met, but not better
        (3, True, False)]     # a control is never a candidate
    comps[0]["res"]["sets"] = comps[0]["res"]["sets"][:3] + ((3,), (4,))   # a vote set missing: incomplete
    comps[0]["c"]["ensembles"]["vote"]["rows"].append({"a": math.nan})
    assert not sc.w11_candidate(comps[0])["candidate"]
    for v, overall in (("worse", "not supported"), ("inconclusive", "not supported"),
                       ("undecided (incomplete)", "undecided (incomplete)")):
        rv = sc.factor_verdicts([_rc("rex", "par", "excess_log_return", "log_return", v, good)])
        assert rv["excess_log_return"]["verdict"] == overall and sc.w10_overall(rv) == overall


def test_w11_config_factor_reads_env_reward(tmp_path):
    d = tmp_path / "fold1" / "cfg" / "seed0"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"env": {"reward": "excess_log_return"}, "data": {}}))
    key, default = sc.FACTORS["w11"]["key"], sc.FACTORS["w11"]["default"]
    assert sc.config_factor(tmp_path, "cfg", [1], [0], key, default) == "excess_log_return"
    assert sc.config_feature_set(tmp_path, "cfg", [1], [0]) == "default"
    (d / "config.yaml").write_text(yaml.safe_dump({"env": {}}))   # no reward: an error, not a silent default
    with pytest.raises(ValueError, match="one env.reward"):
        sc.config_factor(tmp_path, "cfg", [1], [0], key, default)


@pytest.fixture
def w11_root(long_loader, tmp_path):  # noqa: F811
    """Tiny fold runs: par (log_return) -> rex (excess_log_return), rtr (log_return_trade_penalty), ctl
    (dropout, same reward: control). Vote ensembles s0-1."""
    root = tmp_path / "wft"
    fs = tiny_fold_set()
    par, rex, rtr, ctl = (tiny_cfg(n) for n in ("par", "rex", "rtr", "ctl"))
    rex["env"]["reward"], rtr["env"]["reward"] = "excess_log_return", "log_return_trade_penalty"
    ctl["agent"]["dropout"] = 0.2
    for k in (1, 2):
        for cfg in (par, rex, rtr, ctl):
            for seed in (0, 1):
                assert train.run(folds.derive_fold_config(cfg, fs, k), seed, out=root / f"fold{k}",
                                 verbose=False)["status"] == "ok"
            ensemble_eval.evaluate_config(root / f"fold{k}" / cfg["name"], "final", verbose=False,
                                          seeds=[0, 1], mode="vote")
    return root


W11_PAIRS = [("rex", "par"), ("rtr", "par"), ("ctl", "par")]


def _stored_mean(root, config, key, fn=lambda x: x):
    return float(np.mean([fn(json.loads((root / f"fold{k}" / config / f"seed{s}" / "summary.json").read_text())[key])
                          for k in (1, 2) for s in (0, 1)]))


def test_w11_report_end_to_end(w11_root):
    root = w11_root
    assert tiny_cfg("x")["env"]["reward"] == "log_return"
    md, csv, results = sc.build(root, None, None, seeds=(0, 1), sets=((0, 1),), report="w11", pairs=W11_PAIRS)
    res = dict(results)
    assert (res["rex vs par"]["a_factor"], res["rex vs par"]["b_factor"]) == ("excess_log_return", "log_return")
    assert res["rtr vs par"]["a_factor"] == "log_return_trade_penalty"
    assert res["ctl vs par"]["a_factor"] == res["ctl vs par"]["b_factor"] == "log_return"
    comps = []
    for t, r in results:
        c = sc.criteria(r)
        v = sc.w10_verdict(c, 1)
        assert c["pairs"] == 4 and v["complete"] and f"**Verdict: {v['verdict']}**" in md
        comps.append({"child": r["a"], "parent": r["b"], "child_factor": r["a_factor"],
                      "parent_factor": r["b_factor"], "verdict": v["verdict"], "res": r, "c": c})
        # reported, not criteria: the means equal summary.json's final val numbers
        for key, cfg in (("a", r["a"]), ("b", r["b"])):
            assert c[f"{key}_short"] == pytest.approx(
                _stored_mean(root, cfg, "final_val_action_dist", lambda d: d.get("-1", 0.0)), rel=1e-12)
            assert c[f"{key}_mdd"] == pytest.approx(_stored_mean(root, cfg, "final_val_max_drawdown"), rel=1e-12)
            assert c[f"{key}_trades"] == pytest.approx(_stored_mean(root, cfg, "final_val_n_trades"), rel=1e-12)
        assert f"share of hours short (position < 0) A {sc._share(c['a_short'])}" in md
        assert f"| `{r['a']}` | `{r['b']}` | {sc._share(c['a_short'])} vs {sc._share(c['b_short'])} | " \
               f"{sc._num(c['a_trades'], '{:.1f}')} vs {sc._num(c['b_trades'], '{:.1f}')} | " \
               f"{sc._share(c['a_mdd'])} vs {sc._share(c['b_mdd'])} |" in md
    rv = sc.factor_verdicts(comps)
    assert list(rv) == ["excess_log_return", "log_return_trade_penalty"]   # the control is excluded
    for r, d in rv.items():
        assert d["verdict"] == ("supported" if d["comparisons"][0]["verdict"] == "better" else
                                "not supported")
        assert f"| `{r}` | `{d['comparisons'][0]['child']}` vs `par`: {d['comparisons'][0]['verdict']} | " \
               f"{d['verdict']} |" in md
    assert f"W11 overall (supported if at least one reward is supported): **{sc.w10_overall(rv)}**" in md
    for comp in comps[:2]:
        cand = sc.w11_candidate(comp)
        assert f"| `{comp['child']}` | `{comp['child_factor']}` | {comp['verdict']} | {sc._pct(cand['flat'])} | " \
               f"{cand['beats']}/{cand['n']} of 1 |" in md
    assert md.startswith("# W11 training reward") and "W10" not in md and "feature set" not in md
    assert "control (both `log_return`)" in md and "not part of the W11 verdict" in md
    assert "reward `excess_log_return` (parent `log_return`)" in md and "| `ctl` | `log_return` |" not in md
    assert "Vote ensembles per fold" in md and "Parent against the child" in md
    # CSV: W10's layout with reward instead of feature_set, plus short_share
    assert "cut" not in csv.columns and "feature_set" not in csv.columns
    assert {"role", "reward", "control", "short_share", "n_trades", "max_drawdown"} <= set(csv.columns)
    sub = csv[(csv["comparison"] == "rex vs par") & (csv["kind"] == "single")]
    assert set(zip(sub["config"], sub["role"], sub["reward"])) == {("rex", "child", "excess_log_return"),
                                                                  ("par", "parent", "log_return")}
    assert csv[csv["comparison"] == "ctl vs par"]["control"].all() and not sub["control"].any()
    assert sub["short_share"].between(0, 1).all() and csv["short_share"].notna().all()
    # the W10 report on the same runs: all comparisons are feature-set controls, no short_share
    md10, csv10, _ = sc.build(root, None, None, seeds=(0, 1), sets=((0, 1),), report="w10", pairs=W11_PAIRS)
    assert md10.startswith("# W10") and "short_share" not in csv10.columns and "Share short" not in md10


def test_w11_action_dist_checked_and_cli(w11_root, tmp_path):
    root = w11_root
    out, csv = tmp_path / "w11.md", tmp_path / "w11.csv"
    args = ["--root", str(root), "--seeds", "0", "1", "--report", "w11", "--out", str(out), "--csv", str(csv),
            "--pairs"] + [f"{a}:{b}" for a, b in W11_PAIRS]
    assert sc.main(args) == 0
    assert out.read_text().startswith("# W11 training reward") and "short_share" in pd.read_csv(csv).columns
    with pytest.raises(SystemExit):
        sc.main(["--root", str(root), "--seeds", "0", "1", "--report", "w11", "--parent", "par", "--children", "rex"])
    sdir = root / "fold1" / "rex" / "seed0"
    summary = json.loads((sdir / "summary.json").read_text())
    (sdir / "summary.json").write_text(json.dumps({**summary, "final_val_action_dist": {"0": 1.0}}))
    with pytest.raises(ValueError, match="action_dist"):
        sc.build(root, None, None, seeds=(0, 1), sets=((0, 1),), report="w11", pairs=W11_PAIRS)
