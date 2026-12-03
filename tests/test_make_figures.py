"""Smoke test of scripts/make_figures.py on the committed results/ and runs/ (issue #2)."""
import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import make_figures as mf

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch):
    monkeypatch.chdir(REPO)


def test_every_figure_is_written(tmp_path):
    res = mf.make_all(tmp_path)
    groups = mf.experiment_groups()
    assert groups, "no experiment group found in results/experiments.csv"
    assert len(res) == len(mf.BASELINE_FIGS) + len(groups) + len(mf.EXPERIMENT_FIGS)
    for name, (path, table) in res.items():
        assert path.parent == tmp_path, name
        assert path.suffix == ".png" and path.stat().st_size > 10_000, name
        assert len(table) > 0, name


def _fake_eval(d: Path, status: str = "complete") -> dict[str, list[float]]:
    """Write the 4 files src.run_eval writes, in its layout, with known excess returns."""
    from src import run_eval

    d.mkdir(parents=True, exist_ok=True)
    excess = {"agent": [0.10, 0.05, 0.03], "buy_and_hold": [0.0, 0.0, 0.0],
              "always_flat": [0.02, 0.02, 0.02]}
    files = {"agent": run_eval.AGENT_CSV, **run_eval.BASELINE_CSVS}
    for key, ex in excess.items():
        market = [-0.02] * len(ex)
        pd.DataFrame({"episode": range(1, len(ex) + 1),
                      "portfolio_return": [m + e for m, e in zip(market, ex)],
                      "market_return": market, "excess_return": ex, "steps": [743] * len(ex),
                      "total_reward": [0.0] * len(ex)})[run_eval.CSV_COLUMNS].to_csv(d / files[key], index=False)
    (d / run_eval.LOG_FILE).write_text(json.dumps(
        {"status": status, "config_name": "dqn_dueling_gamma0999", "mode": "vote", "seeds": [0, 1, 2, 3, 4]}))
    return excess


def test_eval_file_names_match_run_eval():
    from src import run_eval

    assert mf.EVAL_DIR == Path(run_eval.DEFAULT_OUT).relative_to(run_eval.ROOT)
    assert mf.EVAL_CSVS == {"agent": run_eval.AGENT_CSV, **run_eval.BASELINE_CSVS}
    assert mf.EVAL_LOG == run_eval.LOG_FILE


def test_eval_slot_pending_without_results(tmp_path):
    path, table = mf.fig_final_summary(tmp_path / "fig", eval_dir=tmp_path / "no_eval")
    assert path.exists()
    assert set(table["window"]) == {"single", "wf3"}


def test_eval_slot_pending_while_eval_not_complete(tmp_path):
    _fake_eval(tmp_path / "eval", status="started")
    assert mf.load_eval(tmp_path / "eval") is None
    _, table = mf.fig_final_summary(tmp_path / "fig", eval_dir=tmp_path / "eval")
    assert "eval" not in set(table["window"])


def test_eval_slot_shows_run_eval_results(tmp_path):
    excess = _fake_eval(tmp_path / "eval")
    path, table = mf.fig_final_summary(tmp_path / "fig", eval_dir=tmp_path / "eval")
    assert path.stat().st_size > 10_000
    ev = table[table.window == "eval"].set_index("agent")
    assert list(ev.index) == ["final agent: dqn_dueling_gamma0999 (vote, 5 seeds)", "buy & hold", "always flat"]
    for (label, row), key in zip(ev.iterrows(), ["agent", "buy_and_hold", "always_flat"]):
        assert row["excess_%"] == pytest.approx(100 * np.mean(excess[key]))
        assert row["std_%"] == pytest.approx(100 * np.std(excess[key], ddof=1))


def test_only_the_guarded_slot_touches_eval():
    src = inspect.getsource(mf)
    # The eval directory is spelled once, in the EVAL_DIR constant; no other path under eval/.
    assert src.count('Path("eval")') == 1 and "eval/" not in src
    tree = ast.parse(src)

    def users(name):
        return {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                for n in ast.walk(f) if isinstance(n, ast.Name) and n.id == name}

    assert users("EVAL_DIR") == {"fig_final_summary", "fig_eval"}
    assert users("EVAL_CSVS") == {"load_eval"} and users("EVAL_LOG") == {"load_eval"}
    assert {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
            for n in ast.walk(f) if isinstance(n, ast.Name) and n.id == "load_eval"} == {"fig_final_summary", "fig_eval"}
    # load_eval reads only after checking that every file exists.
    body = inspect.getsource(mf.load_eval)
    assert body.index("p.exists()") < body.index("read_text") < body.index("pd.read_csv")
    # No env, data or split code (eval split, downloads) is imported.
    imported = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in n.names} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any(str(m).startswith("src") for m in imported)


def test_fig_eval_draws_nothing_until_eval_complete(tmp_path):
    assert mf.fig_eval(tmp_path / "fig", eval_dir=tmp_path / "no_eval") is None
    _fake_eval(tmp_path / "eval", status="started")
    assert mf.fig_eval(tmp_path / "fig", eval_dir=tmp_path / "eval") is None
    assert not (tmp_path / "fig" / "03_eval.png").exists()


def test_fig_eval_shows_run_eval_results(tmp_path):
    _fake_eval(tmp_path / "eval")
    path, table = mf.fig_eval(tmp_path / "fig", eval_dir=tmp_path / "eval")
    assert path.exists() and len(table) == 3 and "portfolio_%" in table
