"""W7: ensemble modes (mean_q / vote), ensemble_eval member selection and output naming, and
src.ensemble_report aggregation on hand-made summaries. No real data, no real training (the one
eval test trains two tiny synthetic runs, like tests/test_walkforward.py)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src import ensemble_eval, ensemble_report as er, folds, train
from src.agents.dqn import DQNAgent, DQNConfig
from src.agents.ensemble import EnsembleAgent, ensemble_dir_name, seed_spec
from src.envs import make_env
from src.metrics import compute_metrics, run_episode
from tests.test_walkforward import FakeQ, long_loader, tiny_cfg, tiny_fold_set  # noqa: F401 (fixture)

# --- EnsembleAgent modes ---------------------------------------------------------------------


def test_vote_hand_checked_and_differs_from_mean_q():
    a, b, c = FakeQ([1.0, 0.0, 0.0]), FakeQ([0.0, 0.1, 0.0]), FakeQ([0.0, 0.1, 0.0])
    # greedy actions 0, 1, 1 -> vote 1; mean Q [1/3, 0.067, 0] -> mean_q picks 0
    assert EnsembleAgent([a, b, c], mode="vote").choose_action_eval(None) == 1
    assert EnsembleAgent([a, b, c], mode="mean_q").choose_action_eval(None) == 0
    assert EnsembleAgent([a, b, c], mode="vote").votes(None).tolist() == [1, 2, 0]


def test_vote_ties_broken_by_mean_q_then_lowest_index():
    # 1 vote each for 0 and 1; mean Q [0.1, 0.45, 0] -> 1
    assert EnsembleAgent([FakeQ([0.2, 0, 0]), FakeQ([0, 0.9, 0])], mode="vote").choose_action_eval(None) == 1
    # tie 0 vs 1, mean Q [0.5, 0.5, 0.9]: action 2 has the best mean Q but no vote -> not eligible;
    # 0 and 1 have equal mean Q -> lowest index 0. mean_q would pick 2.
    m = [FakeQ([1.0, 0.0, 0.9]), FakeQ([0.0, 1.0, 0.9])]
    assert EnsembleAgent(m, mode="vote").choose_action_eval(None) == 0
    assert EnsembleAgent(m, mode="mean_q").choose_action_eval(None) == 2
    # a member's own tie goes to its lowest index: [1, 1, 0] votes 0; with [0, 0, 1] -> tie 0 vs 2,
    # mean Q [0.5, 0.5, 0.5] -> 0
    assert EnsembleAgent([FakeQ([1, 1, 0]), FakeQ([0, 0, 1])], mode="vote").choose_action_eval(None) == 0


def test_vote_of_one_equals_member_and_mean_q_is_default(tmp_path):
    torch.manual_seed(0)
    agent = DQNAgent(7, 5, DQNConfig(hidden=[16, 16], dueling=True))
    agent.save(tmp_path / "m.pt")
    states = np.random.default_rng(1).normal(size=(300, 7)).astype(np.float32)
    want = [agent.choose_action_eval(s) for s in states]
    for mode in ("vote", "mean_q"):
        ens = EnsembleAgent.from_paths([tmp_path / "m.pt"], mode=mode)
        assert [ens.choose_action_eval(s) for s in states] == want
    a, b = FakeQ([1.0, 0.0, 0.2]), FakeQ([0.0, 0.9, 0.3])
    assert EnsembleAgent([a, b]).mode == "mean_q"
    np.testing.assert_allclose(EnsembleAgent([a, b], mode="vote").q_values(None), [0.5, 0.45, 0.25])
    with pytest.raises(ValueError, match="mode"):
        EnsembleAgent([a], mode="median")


# --- naming / member selection ---------------------------------------------------------------


def test_seed_spec_and_dir_names():
    assert seed_spec(range(5)) == "0-4" and seed_spec([9, 5, 6, 7, 8]) == "5-9" and seed_spec([3]) == "3"
    assert seed_spec([0, 2, 5]) == "0_2_5"
    assert ensemble_dir_name("final", "mean_q", range(5)) == "ensemble_final"          # backwards compatible
    assert ensemble_dir_name("best", "mean_q", range(5)) == "ensemble_best"
    assert ensemble_dir_name("final", "vote", range(5)) == "ensemble_final_vote_s0-4"
    assert ensemble_dir_name("final", "mean_q", range(5, 10)) == "ensemble_final_mean_q_s5-9"
    assert ensemble_dir_name("final", "mean_q", range(5, 15)) == "ensemble_final_mean_q_s5-14"
    assert ensemble_dir_name("final", "vote", [0, 2]) == "ensemble_final_vote_s0_2"


def _fake_seed(cdir, seed, status="ok", ckpt=True):
    d = cdir / f"seed{seed}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"status": status}))
    if ckpt:
        (d / "model_final.pt").write_bytes(b"")


def test_missing_member_is_an_error(tmp_path, capsys):
    cdir = tmp_path / "wf" / "fold1" / "c"
    _fake_seed(cdir, 0)
    _fake_seed(cdir, 1, status="failed")
    _fake_seed(cdir, 2, ckpt=False)
    _fake_seed(cdir, 3)
    assert [s for s, _ in ensemble_eval.members_of(cdir, "final", [3, 0])] == [0, 3]
    for seeds, msg in (([0, 1], "seed1: status failed"), ([0, 2], "seed2: no model_final.pt"),
                       ([0, 7], "seed7: status missing"), (None, "seed4: status missing")):
        with pytest.raises(ensemble_eval.MissingMemberError, match=msg):
            if seeds is None:   # default = seeds 0-4
                ensemble_eval.evaluate_config(cdir, "final", verbose=False)
            else:
                ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=seeds, mode="vote")
    # the CLI reports it, goes on, exits 1, writes nothing
    assert ensemble_eval.main(["--root", str(tmp_path / "wf"), "--seeds", "0", "1", "--mode", "vote"]) == 1
    assert "seed1: status failed" in capsys.readouterr().out
    assert not any(p.name.startswith("ensemble") for p in cdir.iterdir())


def test_ensemble_eval_vote_variant(long_loader, tmp_path):  # noqa: F811
    root = tmp_path / "wft"
    cfg = folds.derive_fold_config(tiny_cfg(), tiny_fold_set(), 1)
    for seed in (0, 1, 2):
        train.run(cfg, seed, out=root / "fold1", verbose=False)
    cdir = root / "fold1" / "tiny"
    s = ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=[2, 0, 1], mode="vote")
    assert (s["members"], s["mode"], s["weights"], s["variant"]) == ([0, 1, 2], "vote", "final",
                                                                      "ensemble_final_vote_s0-2")
    on_disk = json.loads((cdir / "ensemble_final_vote_s0-2" / "summary.json").read_text())
    assert on_disk["mode"] == "vote" and on_disk["members"] == [0, 1, 2]
    ens = EnsembleAgent.from_paths([cdir / f"seed{k}" / "model_final.pt" for k in (0, 1, 2)], mode="vote")
    resolved = yaml.safe_load((cdir / "seed0" / "config.yaml").read_text())
    m = compute_metrics(run_episode(ens, make_env(resolved, "val")))
    assert m["excess_return"] == s["val_excess_return"] and m["n_trades"] == s["val_n_trades"]
    s2 = ensemble_eval.evaluate_config(cdir, "final", verbose=False, seeds=[0, 2])
    assert s2["variant"] == "ensemble_final_mean_q_s0_2" and (cdir / "ensemble_final_mean_q_s0_2").is_dir()


# --- report on hand-made summaries -----------------------------------------------------------

OFF = {1: 0.0, 2: -0.10, 3: 0.05}
MARKET = {1: 0.1, 2: -0.2, 3: 0.0}


def write_report_root(root):
    """3 folds x seeds 0-14 of config C: excess = OFF[k] + 0.01 * seed (fold 3 seed 14 failed)."""
    for k in OFF:
        for s in range(15):
            d = root / f"fold{k}" / "C" / f"seed{s}"
            d.mkdir(parents=True)
            summ = {"status": "ok", "final_val_excess_return": OFF[k] + 0.01 * s, "final_val_sharpe": float(s),
                    "final_val_n_trades": 100 + s, "val_market_return": MARKET[k]}
            if (k, s) == (3, 14):
                summ = {"status": "failed"}
            (d / "summary.json").write_text(json.dumps(summ))

    def ens(k, seeds, mode, ex, legacy=False):
        d = root / f"fold{k}" / "C" / ensemble_dir_name("final", mode, seeds)
        d.mkdir(parents=True)
        s = {"members": list(seeds), "val_excess_return": ex, "val_sharpe": 1.0, "val_n_trades": 50,
             "val_market_return": MARKET[k], "status": "ok"}
        if not legacy:
            s |= {"mode": mode, "weights": "final"}
        (d / "summary.json").write_text(json.dumps(s))
    for k, ex in zip(OFF, (0.05, -0.05, 0.13)):
        ens(k, range(5), "mean_q", ex, legacy=True)       # an old ensemble_final summary has no mode
    for k, ex in zip(OFF, (0.02, 0.01, -0.01)):
        ens(k, range(5, 10), "mean_q", ex)
    ens(1, range(5, 10), "vote", 0.04)                     # other folds missing


def test_ensemble_report_by_hand(tmp_path):
    root = tmp_path / "wf"
    write_report_root(root)
    summ, market, fold_list = er.build(root, ["C", "X"])
    assert fold_list == [1, 2, 3] and market == pytest.approx(MARKET)
    c = summ["C"]
    f1 = c["single"][1]
    assert f1["n"] == 15 and f1["val_excess_return"]["mean"] == pytest.approx(0.07)
    assert f1["val_excess_return"]["std"] == pytest.approx(np.std(np.arange(15) * 0.01, ddof=1))
    assert (f1["val_excess_return"]["min"], f1["val_excess_return"]["max"]) == (pytest.approx(0.0), pytest.approx(0.14))
    assert f1["groups"] == {"0-4": pytest.approx(0.02), "5-9": pytest.approx(0.07), "10-14": pytest.approx(0.12)}
    assert f1["pairwise"] == pytest.approx(0.01 * 16 / 3)          # mean |i - j| over pairs of 0..14 = 16/3
    assert f1["group_diff"] == pytest.approx(0.05)
    f3 = c["single"][3]
    assert f3["n"] == 14 and f3["groups"]["10-14"] == pytest.approx(0.05 + 0.115) and f3["group_counts"]["10-14"] == 4
    mean_row = c["single"]["mean"]                                   # seed means over folds, seed 14 dropped
    assert mean_row["n"] == 14
    assert mean_row["val_excess_return"]["mean"] == pytest.approx(-0.05 / 3 + 0.065)
    assert mean_row["val_n_trades"]["mean"] == pytest.approx(106.5)

    e = c["ens"][("0-4", "mean_q")]
    assert [e[k]["gain"] for k in (1, 2, 3)] == [pytest.approx(0.03), pytest.approx(0.03), pytest.approx(0.06)]
    assert e["mean"]["val_excess_return"] == pytest.approx(0.13 / 3) and e["mean"]["gain"] == pytest.approx(0.04)
    assert e["positive"] == (2, 3) and e["pos_2of3"] is True
    assert e["above_flat"] is True                                   # 0.0433 > always-flat mean 0.0333
    e = c["ens"][("5-9", "mean_q")]
    assert e["mean"]["val_excess_return"] == pytest.approx(0.02 / 3) and e["above_flat"] is False
    assert e["positive"] == (2, 3) and e[2]["gain"] == pytest.approx(0.01 - (-0.03))
    e = c["ens"][("5-9", "vote")]
    assert e[1]["val_excess_return"] == pytest.approx(0.04) and e[2] is None and e["positive"] is None
    assert math.isnan(e["mean"]["val_excess_return"])
    assert all(c["ens"][("5-14", m)][k] is None for m in ("mean_q", "vote") for k in (1, 2, 3))
    d = c["diff"][("0-4", "5-9", "mean_q")]
    assert [d[k] for k in (1, 2, 3, "mean")] == [pytest.approx(x) for x in (0.03, 0.06, 0.14, 0.11 / 3)]
    assert c["diff"][("0-4", "5-9", "vote")][1] is None   # missing
    assert summ["X"]["single"][1]["n"] == 0 and summ["X"]["status"] == {"missing": 45}

    md = er.markdown(summ, market, fold_list)
    assert "| always-flat excess | -10.0% | +20.0% | +0.0% | +3.3% |" in md
    assert "| s0-4 mean_q | +3.0% | +3.0% | +6.0% | +4.0% | 2/3 | yes | yes |" in md
    assert "| s5-9 vote | +4.0% (+1.00, 50) | missing | missing | missing |" in md
    assert "| fold 1 | 3.0 pp |" in md and "5.3 pp | 5.0 pp |" in md

    out_md, out_csv = tmp_path / "r.md", tmp_path / "r.csv"
    assert er.main(["--root", str(root), "--configs", "C", "--out", str(out_md), "--csv", str(out_csv)]) == 0
    t = pd.read_csv(out_csv)
    assert list(t.columns) == ["config_name", "fold", "variant", "seeds", "mode", "metric", "stat", "value"]
    sel = t[(t.variant == "ensemble") & (t.seeds == "0-4") & (t["mode"] == "mean_q") & (t.metric == "ensemble_gain")
            & (t.fold == "mean")]
    assert sel["value"].item() == pytest.approx(0.04)
    sel = t[(t.variant == "ensemble_diff") & (t.seeds == "0-4 vs 5-9") & (t["mode"] == "mean_q") & (t.fold == "3")]
    assert sel["value"].item() == pytest.approx(0.14)
    assert t[(t.variant == "always_flat") & (t.fold == "2")]["value"].item() == pytest.approx(0.2)


def test_report_rejects_wrong_members(tmp_path):
    root = tmp_path / "wf"
    write_report_root(root)
    p = root / "fold2" / "C" / "ensemble_final_mean_q_s5-9" / "summary.json"
    s = json.loads(p.read_text())
    p.write_text(json.dumps(s | {"members": [5, 6, 7, 8]}))
    with pytest.raises(ValueError, match="members"):
        er.build(root, ["C"])
    p.write_text(json.dumps(s | {"mode": "vote"}))
    with pytest.raises(ValueError, match="mode"):
        er.build(root, ["C"])


def _write_ens(root, k, seeds, mode, ex):
    d = root / f"fold{k}" / "C" / ensemble_dir_name("final", mode, seeds)
    d.mkdir(parents=True)
    d.joinpath("summary.json").write_text(json.dumps({
        "members": list(seeds), "mode": mode, "weights": "final", "val_excess_return": ex, "val_sharpe": 1.0,
        "val_n_trades": 50, "val_market_return": MARKET[k], "status": "ok"}))


def test_report_gaps_and_gain_reasons(tmp_path):
    root = tmp_path / "wf"
    write_report_root(root)   # s0-4: .05 -.05 .13 | s5-9: .02 .01 -.01 (mean_q); s5-9 vote fold 1 only
    for k, ex in zip(OFF, (0.10, 0.00, 0.08)):
        _write_ens(root, k, range(10, 15), "mean_q", ex)
    for k, ex in zip(OFF, (0.03, -0.02, 0.05)):
        _write_ens(root, k, range(5, 15), "mean_q", ex)
    summ, market, fold_list = er.build(root, ["C"])
    d = summ["C"]["diff"]
    want = {("0-4", "5-9"): (0.03, 0.06, 0.14, 0.11 / 3), ("0-4", "10-14"): (0.05, 0.05, 0.05, 0.05 / 3),
            ("5-9", "10-14"): (0.08, 0.01, 0.09, 0.16 / 3), ("5-14", "0-4"): (0.02, 0.03, 0.08, 0.07 / 3)}
    for (a, b), vals in want.items():
        assert [d[(a, b, "mean_q")][k] for k in (1, 2, 3, "mean")] == [pytest.approx(v) for v in vals]
    # mean of the 3 disjoint gaps; the fold-mean row is a difference of fold-mean values (0.32/9),
    # not the mean of the per-fold gaps (which would be (0.16/3 + 0.04 + 0.28/3) / 3)
    assert [d[(er.DISJOINT_MEAN, "mean_q")][k] for k in (1, 2, 3, "mean")] == \
        [pytest.approx(v) for v in (0.16 / 3, 0.04, 0.28 / 3, 0.32 / 9)]
    assert all(v is None for key, g in d.items() if key[-1] == "vote" for v in g.values())   # missing
    # gain: fold 3 seed 14 failed -> reason, and the fold mean is n/a too
    e = summ["C"]["ens"][("10-14", "mean_q")]
    assert e[1]["gain"] == pytest.approx(0.10 - 0.12) and e[1]["gain_note"] is None
    assert math.isnan(e[3]["gain"]) and e[3]["gain_note"] == "member result missing (14)"
    assert math.isnan(e["mean"]["gain"]) and e["mean"]["gain_note"] == "member result missing (14)"

    md = er.markdown(summ, market, fold_list)
    assert ("| mean_q | fold 1 | 3.0 pp | 5.0 pp | 8.0 pp | 5.3 pp | 2.0 pp | 5.3 pp | 5.0 pp |") in md
    assert ("| mean_q | mean over folds | 3.7 pp | 1.7 pp | 5.3 pp | 3.6 pp | 2.3 pp |") in md
    assert "| vote | fold 2 | missing | missing | missing | missing | missing |" in md
    assert "| s10-14 mean_q | -2.0% | -2.0% | n/a (member result missing (14)) | n/a (member result missing (14)) |" in md
    assert "| fold 3 | 14 | " in md and "+7.0% (n=5) | +12.0% (n=5) | +16.5% (n=4) |" in md

    # report --seeds 0-9: the 10-14 members are excluded -> labelled, not a bare NaN
    summ2, market2, _ = er.build(root, ["C"], seeds=range(10))
    e = summ2["C"]["ens"][("5-14", "mean_q")]
    assert math.isnan(e[1]["gain"]) and e[1]["gain_note"] == "members 10-14 not in --seeds"
    md2 = er.markdown(summ2, market2, fold_list, seeds=range(10))
    assert "n/a (members 10-14 not in --seeds)" in md2 and "n/a (n=0)" in md2
    t = er.tidy(summ, market, fold_list)
    sel = t[(t.variant == "ensemble_diff") & (t.seeds == "mean of disjoint 5-seed pairs") & (t["mode"] == "mean_q")
            & (t.fold == "mean")]
    assert sel["value"].item() == pytest.approx(0.32 / 9)
    sel = t[(t.variant == "ensemble_diff") & (t.seeds == "5-14 vs 0-4") & (t["mode"] == "vote") & (t.fold == 1)]
    assert sel["stat"].item() == "missing" and math.isnan(sel["value"].item())
