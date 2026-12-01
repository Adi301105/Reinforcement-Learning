"""Environment sanity checks: Python version, pinned packages, package layout, TradingEnv."""

import ast
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "Project_Instruction_New_Class.ipynb"
REQUIREMENTS = ROOT / "requirements.txt"


def notebook_pins() -> list[str]:
    """The `requirements = [...]` list from the notebook's install cell."""
    nb = json.loads(NOTEBOOK.read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "requirements" for t in node.targets)
            ):
                return ast.literal_eval(node.value)
    raise AssertionError("no `requirements = [...]` cell found in the notebook")


def requirement_pins() -> dict[str, str]:
    pins = {}
    for line in REQUIREMENTS.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, ver = line.split("==", 1)
            pins[name.strip()] = ver.strip()
    return pins


def test_python_version():
    assert sys.version_info[:2] == (3, 12)


def test_imports():
    import gym_trading_env  # noqa: F401
    import gymnasium  # noqa: F401
    import torch  # noqa: F401
    import yaml  # noqa: F401

    import src  # noqa: F401
    import src.agents  # noqa: F401


def test_notebook_pins_in_requirements():
    pins = notebook_pins()
    assert pins, "notebook install cell has no pins"
    req_lines = {line.strip() for line in REQUIREMENTS.read_text().splitlines()}
    missing = [p for p in pins if p not in req_lines]
    assert not missing, f"notebook pins missing from requirements.txt: {missing}"


@pytest.mark.parametrize("package,pinned", sorted(requirement_pins().items()))
def test_installed_versions_match_requirements(package, pinned):
    assert version(package) == pinned


def test_trading_env_constructs_and_steps():
    import gym_trading_env  # noqa: F401  (registers "TradingEnv")
    import gymnasium as gym

    n = 50
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    index = pd.date_range("2025-01-01", periods=n, freq="h", name="date_open")  # UTC-naive
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": rng.uniform(1, 10, n),
        },
        index=index,
    )
    df["feature_close"] = df["close"].pct_change().fillna(0.0)

    env = gym.make(
        "TradingEnv",
        name="TEST",
        df=df,
        positions=[-1, 0, 0.5, 1, 2],
        trading_fees=0.01 / 100,
        borrow_interest_rate=0.0003 / 100,
        verbose=0,
    )
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert np.isfinite(reward)
    assert not terminated
    env.close()
