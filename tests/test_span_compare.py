"""W8 common-span comparison (src.span_compare): the cut on hand-built histories, identity at the own
start, and an end-to-end run on tiny synthetic fold runs (parent without window, child windows=4)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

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
