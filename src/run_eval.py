"""THE single final evaluation on the eval period (2026-08-17 -> 2026-09-17 UTC). Run it once, at the end.

    .venv/bin/python -m src.run_eval --config <name | runs/final/<name>> --seeds 0 1 2 3 4 --mode vote \\
                                     --i-am-sure-this-is-final [--num-episodes 10] [--out eval]

Refuses (non-zero exit, before any data or model is loaded):
- without --i-am-sure-this-is-final (exit 2);
- if any output (evaluation_results.csv, the baseline CSVs, eval_log.json, render_logs/) already
  exists in --out, unless --overwrite-existing-eval (exit 3), which deletes them first (after the
  ensemble and env have loaded): the eval period is evaluated once;
- if the git working tree is dirty outside runs/ and eval/, or git is unavailable (exit 4), so the
  logged commit really is the code that ran. Members trained from a dirty tree (summary.json
  git_dirty not false) are refused too (src.final.load_final_ensemble).

Relative --config / --root / --out paths are resolved against the repo root, not the CWD. A warning
is printed and logged if --seeds differs from the seed directories present under <root>/<config>.

Then: load the final ensemble (src.final.load_final_ensemble: final weights of every seed, identical
configs and normalizer stats), build env_eval = make_env(cfg, "eval") (z-scored with the final
training's normalizer.json via cfg.data.normalizer_path), write eval_log.json with status "started"
(commit, config, seeds, mode, hashes, eval-frame sha256), and run the notebook's UNMODIFIED
evaluate_agent (src.notebook_eval) exactly as cell 18 calls it:
    evaluate_agent(agent, env_eval, num_episodes=10, render=True,
                   csv_path=<out>/evaluation_results.csv, renderer_logs_dir=<out>/render_logs)
(render=True prints each episode, sleeps 1 s and saves a render log per episode). Then the same
function on the same env for two constant-position baselines, with render=False (no render logs, so
render_logs/ holds the agent's episodes only): buy & hold (always the index of position 1) and
always flat (index of position 0). eval_log.json is then rewritten with status "complete" and a
summary of each CSV.

The eval env uses the library's default initial position ('random', drawn from the global
np.random at every reset), so set_seed(--env-seed, default 0) is called right before each
evaluate_agent call: the agent and both baselines see the same initial positions; the seed is logged.

Outputs in --out (default <repo>/eval): evaluation_results.csv, render_logs/, baseline_buy_and_hold.csv,
baseline_always_flat.csv, eval_log.json (status, timestamps, git commit / dirty, command line, config
name and full resolved config, seeds, mode, num_episodes, env RNG seed, normalizer path + sha256,
member model paths + sha256, eval frame range + sha256, warnings, CSV summaries).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import datetime as dt
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "eval"
DEFAULT_ROOT = "runs/final"
DEFAULT_ENV_SEED = 0
AGENT_CSV = "evaluation_results.csv"
BASELINE_CSVS = {"buy_and_hold": "baseline_buy_and_hold.csv", "always_flat": "baseline_always_flat.csv"}
LOG_FILE = "eval_log.json"
AGENT_RENDER_DIR = "render_logs"
OUTPUTS = (AGENT_CSV, *BASELINE_CSVS.values(), LOG_FILE)
RENDER_DIRS = (AGENT_RENDER_DIR,)
EXIT_NOT_SURE, EXIT_EXISTS, EXIT_DIRTY = 2, 3, 4
CSV_COLUMNS = ["episode", "portfolio_return", "market_return", "excess_return", "steps", "total_reward"]


# --- baselines --------------------------------------------------------------------------------

class ConstantPositionAgent:
    """Always the same action index (an index into cfg.env.positions).

    TODO: switch to src.baselines (Ryan) when it lands; this minimal version is enough for the
    two constant-position baselines of the final evaluation.
    """

    def __init__(self, action: int, name: str = "constant"):
        self.action, self.name = int(action), name

    def choose_action_eval(self, state) -> int:
        return self.action


def position_index(positions, value) -> int:
    for i, p in enumerate(positions):
        if float(p) == float(value):
            return i
    raise ValueError(f"position {value} is not in cfg.env.positions {list(positions)}")


def baseline_agents(positions) -> dict:
    return {"buy_and_hold": ConstantPositionAgent(position_index(positions, 1), "buy_and_hold"),
            "always_flat": ConstantPositionAgent(position_index(positions, 0), "always_flat")}


# --- guards -----------------------------------------------------------------------------------

def tree_state(root: Path = ROOT) -> tuple[str | None, bool | None]:
    """(HEAD commit, dirty?) where dirty = modified tracked or untracked non-ignored files outside
    runs/ and eval/. (None, None) if git is unavailable."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)runs", ":(exclude)eval"],
                                cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        return commit, status != ""
    except (OSError, subprocess.CalledProcessError):
        return None, None


def resolve_repo_path(path) -> Path:
    """A relative CLI path is relative to the repo root, not the CWD; absolute paths are kept."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def resolve_config_arg(config: str, root: str) -> tuple[Path, str]:
    """--config 'name' / 'configs/name.yaml' -> (root, name); an existing run dir '<r>/<name>' -> (r, name).
    Relative paths (config and root) are resolved against the repo root, not the CWD."""
    p = resolve_repo_path(config)
    if p.is_dir():
        return p.parent, p.name
    from src.final import config_name_of
    return resolve_repo_path(root), config_name_of(config)


def output_paths(out: Path) -> list[Path]:
    return [out / f for f in OUTPUTS] + [out / d for d in RENDER_DIRS]


def remove_outputs(out: Path) -> list[str]:
    """Delete an earlier evaluation's outputs (CSVs, eval_log.json, render logs); returns what was removed."""
    removed = []
    for p in output_paths(out):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        else:
            continue
        removed.append(str(p))
    return removed


def frame_sha256(df: pd.DataFrame) -> str:
    """sha256 over the eval frame's columns, index and values (pandas row hashes)."""
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in df.columns]).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def seeds_warning(root: Path, name: str, seeds) -> str | None:
    """A warning if --seeds differs from the seed directories present under <root>/<name>."""
    present = sorted(int(p.name[4:]) for p in (Path(root) / name).glob("seed*") if p.name[4:].isdigit())
    asked = sorted(int(s) for s in seeds)
    if present != asked:
        return f"--seeds {asked} differ from the seeds present under {Path(root) / name}: {present}"
    return None


def summarize_csv(df: pd.DataFrame) -> dict:
    out = {"n_rows": int(len(df))}
    for col in ("portfolio_return", "market_return", "excess_return", "total_reward", "steps"):
        out[f"mean_{col}"] = float(df[col].mean())
    out.update(std_excess_return=float(df["excess_return"].std()) if len(df) > 1 else None,
               min_excess_return=float(df["excess_return"].min()),
               max_excess_return=float(df["excess_return"].max()))
    return out


def write_log(log: dict, path: Path) -> None:
    """Atomic write (temp file + os.replace)."""
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(log, indent=2, default=str))
    os.replace(tmp, path)


# --- main -------------------------------------------------------------------------------------

def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, help="config name, configs/<name>.yaml or runs/final/<name>")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--mode", choices=("vote", "mean_q"), required=True)
    parser.add_argument("--i-am-sure-this-is-final", action="store_true", dest="sure",
                        help="required: this evaluates the eval period, which is done exactly once")
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help=f"output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--root", default=DEFAULT_ROOT, help=f"root of the final runs (default: {DEFAULT_ROOT})")
    parser.add_argument("--env-seed", type=int, default=DEFAULT_ENV_SEED,
                        help="set_seed() before each evaluate_agent call (env's random initial position)")
    parser.add_argument("--overwrite-existing-eval", action="store_true",
                        help="delete and replace existing outputs in --out (the eval period should be evaluated once)")
    args = parser.parse_args(argv)

    if not args.sure:
        print("refusing: this is the single final evaluation on the eval period (2026-08-17 -> 2026-09-17). "
              "Re-run with --i-am-sure-this-is-final once the final agent is fixed. Nothing was loaded.",
              file=sys.stderr)
        return EXIT_NOT_SURE
    out = resolve_repo_path(args.out)
    existing = [str(p) for p in output_paths(out) if p.exists()]
    if existing and not args.overwrite_existing_eval:
        print(f"refusing: the final evaluation already exists ({', '.join(existing)}). It is run once; pass "
              f"--overwrite-existing-eval only if you really mean to replace it.", file=sys.stderr)
        return EXIT_EXISTS
    commit, dirty = tree_state()
    if commit is None or dirty is None:
        print("refusing: git is unavailable, so the commit of the evaluated code cannot be logged.", file=sys.stderr)
        return EXIT_DIRTY
    if dirty:
        print("refusing: the git working tree is dirty outside runs/ and eval/; commit first so the logged "
              f"commit ({commit}) is the code that runs.", file=sys.stderr)
        return EXIT_DIRTY
    if args.num_episodes <= 0:
        parser.error("--num-episodes must be > 0")

    # Only from here on is anything loaded.
    from src.envs import make_env, resolve_normalizer_path
    from src.final import load_final_ensemble, member_dirs, sha256_of
    from src.notebook_eval import evaluate_agent
    from src.splits import EVAL_END, EVAL_START
    from src.utils import set_seed

    root, name = resolve_config_arg(args.config, args.root)
    warnings_ = [w for w in [seeds_warning(root, name, args.seeds)] if w]
    for w in warnings_:
        print(f"warning: {w}", file=sys.stderr, flush=True)
    agent, cfg = load_final_ensemble(root, name, args.seeds, args.mode)  # refuses dirty / non-ok members
    positions = list(cfg["env"]["positions"])
    baselines = baseline_agents(positions)

    env_eval = make_env(cfg, "eval")
    eval_df = env_eval.unwrapped.df
    idx = eval_df.index
    lo, hi = EVAL_START.tz_localize(None), EVAL_END.tz_localize(None)
    if not (idx.min() == lo and idx.max() == hi - pd.Timedelta(hours=1)):
        raise AssertionError(f"eval env data [{idx.min()}, {idx.max()}] is not exactly the eval period [{lo}, {hi})")

    removed = remove_outputs(out) if args.overwrite_existing_eval else []
    out.mkdir(parents=True, exist_ok=True)
    norm_path = cfg["data"].get("normalizer_path")
    norm_abs = resolve_normalizer_path(norm_path) if norm_path else None
    members = [{"seed": int(s), "model_path": str(d / "model_final.pt"), "sha256": sha256_of(d / "model_final.pt"),
                "normalizer_sha256": sha256_of(d / "normalizer.json") if (d / "normalizer.json").exists() else None,
                "summary_git_commit": json.loads((d / "summary.json").read_text()).get("git_commit")}
               for s, d in zip(args.seeds, member_dirs(root, name, args.seeds))]
    log = {
        "status": "started",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit, "git_dirty": dirty,
        "command": " ".join(shlex.quote(a) for a in [sys.executable, "-m", "src.run_eval", *argv]),
        "config_name": name, "config_root": str(root), "config": cfg,
        "seeds": [int(s) for s in args.seeds], "mode": args.mode, "num_episodes": args.num_episodes,
        "env_seed": args.env_seed,
        "env_seed_note": "set_seed(env_seed) before each evaluate_agent call; the eval env's initial "
                         "position is the library default ('random', from the global np.random)",
        "agent_call": "evaluate_agent(agent, env_eval, num_episodes, render=True, csv_path=<out>/"
                      f"{AGENT_CSV}, renderer_logs_dir=<out>/{AGENT_RENDER_DIR}) (notebook cell 18)",
        "baseline_call": "evaluate_agent(baseline, env_eval, num_episodes, render=False, csv_path=<out>/<csv>)",
        "normalizer_path": None if norm_abs is None else str(norm_abs),
        "normalizer_sha256": None if norm_abs is None else sha256_of(norm_abs),
        "members": members,
        "eval_period": {"start": str(EVAL_START), "end": str(EVAL_END), "first_candle": str(idx.min()),
                        "last_candle": str(idx.max()), "n_candles": int(len(idx)),
                        "frame_sha256": frame_sha256(eval_df)},
        "warnings": warnings_,
        "removed_previous_outputs": removed,
    }
    write_log(log, out / LOG_FILE)  # before the first evaluate_agent call

    results = {}
    set_seed(args.env_seed)
    df = evaluate_agent(agent, env_eval, num_episodes=args.num_episodes, render=True,
                        csv_path=out / AGENT_CSV, renderer_logs_dir=out / AGENT_RENDER_DIR)
    results["agent"] = {"csv": str(out / AGENT_CSV), **summarize_csv(df)}
    for key, csv in BASELINE_CSVS.items():
        set_seed(args.env_seed)
        df = evaluate_agent(baselines[key], env_eval, num_episodes=args.num_episodes, render=False,
                            csv_path=out / csv)
        results[key] = {"csv": str(out / csv), **summarize_csv(df)}

    log.update(
        status="complete",
        completed_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        results=results,
        agent_minus_buy_and_hold_mean_excess=results["agent"]["mean_excess_return"]
                                             - results["buy_and_hold"]["mean_excess_return"],
        agent_minus_always_flat_mean_excess=results["agent"]["mean_excess_return"]
                                            - results["always_flat"]["mean_excess_return"])
    write_log(log, out / LOG_FILE)
    r = results
    print(f"final eval ({name}, {args.mode}, seeds {args.seeds}): mean excess agent "
          f"{r['agent']['mean_excess_return']:+.4f}, buy&hold {r['buy_and_hold']['mean_excess_return']:+.4f}, "
          f"always flat {r['always_flat']['mean_excess_return']:+.4f} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
