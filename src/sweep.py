"""Parallel sweep over configs x seeds (issue #1, Setup).

    .venv/bin/python -m src.sweep --configs configs/a.yaml [configs/b.yaml ...] [--seeds 0 1 ...]
        [--workers 16] [--out runs] [--overwrite] [--timeout SECONDS] [--summary-out path.csv]
    .venv/bin/python -m src.sweep --configs ... --report-only [--summary-out path.csv]
    .venv/bin/python -m src.sweep --configs ... --folds configs/folds/wf3.yaml [...]   (walk-forward)

Jobs = every config x its `seeds` list (or --seeds for all configs). Two configs with the same
`name` are an error (they would share run directories).

Each job runs `python -m src.train --config <cfg> --seed <k> --out <out> --quiet` as a
SUBPROCESS from the repo root with OMP_NUM_THREADS = MKL_NUM_THREADS = OPENBLAS_NUM_THREADS = 1,
at most --workers at a time (default 16, see the README benchmark). Its stdout + stderr go to
<out>/<name>/seed<k>/sweep.log (written next to the run dir while the job runs, because train.py
recreates the run dir, and moved into it at the end; overwritten on every attempt).

Walk-forward (--folds, see src/folds.py): jobs = config x fold x seed. For each (config, fold k)
the sweep writes a derived config <out>/<fold_set>/fold<k>/<name>/config_fold.yaml (a copy of
the config with data.train_start / val_start / val_end of that fold, the same name, and top-level
fold: k, fold_set) and runs src.train on it with --out <out>/<fold_set>/fold<k>, so the run dirs
are <out>/<fold_set>/fold<k>/<name>/seed<s>/. Skip / resume / failed handling is the same per run
dir. Two configs with the same name are still an error. Without --folds nothing changes (a
config's data.train_years is then ignored; the sweep prints a warning if it is not 1).

Resumable: a run whose summary.json has status "ok" or "diverged" is skipped unless
--overwrite. Status "failed", no summary.json or no run dir -> the job runs (train.py replaces
an incomplete run dir by itself).

Crash handling: if the child exits non-zero (or 0 without a completed summary) and its
summary.json does not already say "failed" (hard crash, kill, out of memory, --timeout), the
sweep writes summary.json with status "failed": every key train.py writes (src.run_summary),
null where unknown, the config's identifying fields, git commit, and the last lines of sweep.log
in `notes` ("sweep: ..."). A child that train.py itself marked "failed" keeps its summary, and a
completed summary ("ok" / "diverged") is never replaced, even after a timeout or interrupt.

Ctrl-C: running children are terminated and marked "failed" (notes "interrupted"), jobs not
started yet are not run, completed runs are left as they are. Rerunning the same command
resumes the sweep.

Report (also after every sweep, and alone with --report-only): per config the number of runs
by status and mean +- std over seeds (sample std, ddof=1) of the best and final checkpoints'
val excess return, val Sharpe, val n_trades, val share of steps at position -1, train Sharpe
and the train - val Sharpe gap. Only "ok" and "diverged" runs enter the means (null values,
e.g. a diverged run's final_*, are skipped). --summary-out writes the same as one CSV:
kind=run rows (one per config x seed) and kind=mean / kind=std rows (one each per config).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml

from src.folds import derive_fold_config, load_fold_set, train_years_of
from src.run_summary import fold_fields, git_info, make_run_id, summary_template

ROOT = Path(__file__).resolve().parent.parent
COMPLETED = ("ok", "diverged")       # same as src.train.COMPLETED (not imported: no torch here)
DEFAULT_WORKERS = 16
NOTES_TAIL_LINES = 20
THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

# report metrics: (column suffix, label); each exists for the best_ and final_ checkpoint
REPORT_METRICS = [
    ("val_excess_return", "val excess return"),
    ("val_sharpe", "val Sharpe"),
    ("val_n_trades", "val n_trades"),
    ("val_short_share", "val share at position -1"),
    ("train_sharpe", "train Sharpe"),
    ("sharpe_gap", "train - val Sharpe gap"),
]
STATUSES = ("ok", "diverged", "failed", "missing")


@dataclass(frozen=True)
class Job:
    config_path: Path
    name: str
    seed: int
    parent: str | None = None
    group: str | None = None
    change: str | None = None
    algo: str | None = None
    total_steps_planned: int | None = None
    fold: int | None = None
    fold_set: str | None = None
    train_start: str | None = None
    val_start: str | None = None
    val_end: str | None = None

    @property
    def subdir(self) -> Path:
        """Where this job's runs live below --out: "" or <fold_set>/fold<k>."""
        return Path(self.fold_set, f"fold{self.fold}") if self.fold is not None else Path()

    def out_dir(self, out: Path) -> Path:
        """The --out passed to src.train."""
        return Path(out) / self.subdir

    def run_dir(self, out: Path) -> Path:
        return self.out_dir(out) / self.name / f"seed{self.seed}"

    @property
    def label(self) -> str:
        return f"{self.name} fold{self.fold} seed{self.seed}" if self.fold is not None else f"{self.name} seed{self.seed}"


# --- configs / jobs ----------------------------------------------------------------------------

def load_configs(paths) -> list[tuple[Path, dict]]:
    """[(absolute path, cfg)]; ValueError if two configs share a name."""
    out, seen = [], {}
    for p in paths:
        p = Path(p).resolve()
        cfg = yaml.safe_load(p.read_text())
        name = cfg.get("name")
        if not name:
            raise ValueError(f"{p}: config has no name")
        if name in seen:
            raise ValueError(f"configs {seen[name]} and {p} share the name {name!r}")
        seen[name] = p
        out.append((p, cfg))
    return out


def expand_jobs(configs: list[tuple[Path, dict]], seeds=None) -> list[Job]:
    """Every config x (its `seeds`, or the override `seeds`), in config order."""
    jobs = []
    for path, cfg in configs:
        cfg_seeds = seeds if seeds is not None else cfg.get("seeds")
        if not cfg_seeds:
            raise ValueError(f"{path}: no seeds (set `seeds:` in the config or pass --seeds)")
        for s in cfg_seeds:
            jobs.append(Job(path, cfg["name"], int(s), cfg.get("parent"), cfg.get("group"), cfg.get("change"),
                            cfg.get("agent", {}).get("algo"), cfg.get("train", {}).get("total_steps"),
                            **fold_fields(cfg)))
    return jobs


def fold_config_path(out, fold_set_name: str, k: int, name: str) -> Path:
    return Path(out).resolve() / fold_set_name / f"fold{k}" / name / "config_fold.yaml"


def expand_fold_configs(configs: list[tuple[Path, dict]], fold_set: dict, out="runs") -> list[tuple[Path, dict]]:
    """[(path of the derived config, derived config)] for every config x fold, in config then fold
    order. Pure: nothing is written (write_fold_configs does that)."""
    derived = []
    for _, cfg in configs:
        train_years_of(cfg)  # validates data.train_years
        for k in range(1, len(fold_set["folds"]) + 1):
            derived.append((fold_config_path(out, fold_set["name"], k, cfg["name"]),
                            derive_fold_config(cfg, fold_set, k)))
    return derived


def write_fold_configs(derived: list[tuple[Path, dict]]) -> None:
    for path, cfg in derived:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def expand_fold_jobs(configs: list[tuple[Path, dict]], fold_set: dict, seeds=None, out="runs") -> list[Job]:
    """Every config x fold x seed (config, then fold, then seed order); job.config_path is the
    derived config_fold.yaml (written by write_fold_configs before the jobs run)."""
    return expand_jobs(expand_fold_configs(configs, fold_set, out), seeds)


def train_command(job: Job, out: Path, overwrite: bool) -> list[str]:
    """The child process of one job (tests replace it with a fake trainer)."""
    cmd = [sys.executable, "-m", "src.train", "--config", str(job.config_path), "--seed", str(job.seed),
           "--out", str(job.out_dir(out)), "--quiet"]
    return cmd + (["--overwrite"] if overwrite else [])


def read_summary(run_dir: Path) -> dict | None:
    try:
        s = json.loads((Path(run_dir) / "summary.json").read_text())
        return s if isinstance(s, dict) else None
    except (OSError, ValueError):
        return None


def run_status(run_dir: Path) -> str | None:
    s = read_summary(run_dir)
    return s.get("status") if s else None


def write_failed_summary(job: Job, run_dir: Path, notes: str, wall_time_s: float | None) -> None:
    """summary.json with status "failed" and EVERY key train.py writes (src.run_summary): what the
    sweep knows is filled in, everything else is null. notes starts with "sweep: "."""
    run_dir.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_info()
    summary = summary_template(
        fold=job.fold, fold_set=job.fold_set, train_start=job.train_start, val_start=job.val_start,
        val_end=job.val_end, run_id=make_run_id(job.name, job.seed, job.fold, job.fold_set), config_name=job.name, parent=job.parent, group=job.group,
        change=job.change, algo=job.algo, seed=job.seed, git_commit=commit, git_dirty=dirty,
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        wall_time_s=wall_time_s, total_steps_planned=job.total_steps_planned, status="failed",
        notes=f"sweep: {notes}")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def _tail(path: Path, n: int = NOTES_TAIL_LINES) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-n:])


# --- running -----------------------------------------------------------------------------------

class Sweep:
    """Runs jobs in a thread pool, one subprocess per job. stop() terminates running children."""

    def __init__(self, jobs: list[Job], out="runs", workers: int = DEFAULT_WORKERS, overwrite: bool = False,
                 timeout: float | None = None, command: Callable[[Job, Path, bool], list[str]] = train_command,
                 verbose: bool = True):
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        self.jobs, self.out = jobs, Path(out).resolve()
        self.workers, self.overwrite, self.timeout = workers, overwrite, timeout
        self.command, self.verbose = command, verbose
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()
        self.results: list[dict] = []

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def pending(self) -> tuple[list[Job], list[Job]]:
        """(jobs to run, jobs skipped because they already completed)."""
        if self.overwrite:
            return list(self.jobs), []
        todo, skipped = [], []
        for job in self.jobs:
            (skipped if run_status(job.run_dir(self.out)) in COMPLETED else todo).append(job)
        return todo, skipped

    def stop(self) -> None:
        """Do not start more jobs; terminate the running children (SIGTERM, then SIGKILL)."""
        self._stop.set()
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            if p.poll() is None:
                p.terminate()
        deadline = time.monotonic() + 10
        for p in procs:
            try:
                p.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()

    def run_job(self, job: Job) -> dict:
        if self._stop.is_set():
            return {"job": job, "status": "not started", "returncode": None, "wall_time_s": 0.0}
        run_dir = job.run_dir(self.out)
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_log = run_dir.parent / f".seed{job.seed}.sweep.log"
        env = {**os.environ, **THREAD_ENV, "PYTHONUNBUFFERED": "1"}  # stdout/stderr in order in sweep.log
        t0 = time.perf_counter()
        note = None
        with open(tmp_log, "w") as log:
            proc = subprocess.Popen(self.command(job, self.out, self.overwrite), cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            with self._lock:
                self._procs.add(proc)
            if self._stop.is_set():  # stop() ran between the check above and Popen
                proc.terminate()
            try:
                rc = proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
                note = f"timeout after {self.timeout} s (killed by sweep)"
            finally:
                with self._lock:
                    self._procs.discard(proc)
        wall = time.perf_counter() - t0
        if note is None and self._stop.is_set() and rc != 0:
            note = "interrupted (sweep stopped, child terminated)"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "sweep.log"
        shutil.move(tmp_log, log_path)

        status = run_status(run_dir)
        if status in COMPLETED:
            # a completed summary always wins, even after a timeout / interrupt or a non-zero exit
            # (the child may have finished just before it was killed)
            return {"job": job, "status": status, "returncode": rc, "wall_time_s": wall}
        if note is not None or status != "failed":
            reason = note or (f"exit code {rc}" + ("" if rc != 0 else " but no completed summary.json"))
            write_failed_summary(job, run_dir, f"{reason}; last lines of sweep.log:\n{_tail(log_path)}", wall)
            status = "failed"
        return {"job": job, "status": status, "returncode": rc, "wall_time_s": wall}

    def run(self) -> list[dict]:
        todo, skipped = self.pending()
        self._log(f"sweep: {len(self.jobs)} jobs, {len(skipped)} already completed (skipped), "
                  f"{len(todo)} to run on {self.workers} workers -> {self.out}")
        self.results = [{"job": j, "status": "skipped", "returncode": None, "wall_time_s": 0.0} for j in skipped]
        pool = ThreadPoolExecutor(max_workers=self.workers)
        try:
            futures = [pool.submit(self.run_job, j) for j in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                self.results.append(r)
                j = r["job"]
                self._log(f"[{i}/{len(todo)}] {j.label}: {r['status']} "
                          f"(exit {r['returncode']}, {r['wall_time_s']:.0f} s)")
        except BaseException:
            self.stop()
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        return self.results


# --- report ------------------------------------------------------------------------------------

def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else math.nan


def run_row(job_name: str, seed: int, summary: dict | None, fold: int | None = None) -> dict:
    row = {"kind": "run", "config_name": job_name, "fold": fold, "seed": seed,
           "status": (summary or {}).get("status") or "missing", "best_step": None}
    if summary is None:
        return row
    row["best_step"] = summary.get("best_step")
    for p in ("best_", "final_"):
        row[f"{p}val_excess_return"] = _num(summary.get(f"{p}val_excess_return"))
        row[f"{p}val_sharpe"] = _num(summary.get(f"{p}val_sharpe"))
        row[f"{p}val_n_trades"] = _num(summary.get(f"{p}val_n_trades"))
        dist = summary.get(f"{p}val_action_dist")
        row[f"{p}val_short_share"] = float(dist.get("-1", 0.0)) if isinstance(dist, dict) else math.nan
        row[f"{p}train_sharpe"] = _num(summary.get(f"{p}train_sharpe"))
        row[f"{p}sharpe_gap"] = row[f"{p}train_sharpe"] - row[f"{p}val_sharpe"]
    return row


def collect(jobs: list[Job], out="runs") -> pd.DataFrame:
    """One kind=run row per job (status "missing" if the run dir has no summary.json). A `fold`
    column is added only for walk-forward jobs; the aggregates then pool all folds x seeds
    (per-fold detail: src.walkforward_report)."""
    rows = [run_row(j.name, j.seed, read_summary(j.run_dir(out)), j.fold) for j in jobs]
    has_folds = any(j.fold is not None for j in jobs)
    cols = ["kind", "config_name"] + (["fold"] if has_folds else []) + ["seed", "status", "best_step"] + \
        [f"{p}{m}" for m, _ in REPORT_METRICS for p in ("best_", "final_")]
    return pd.DataFrame(rows).reindex(columns=cols)


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    """kind=mean and kind=std rows per config over its ok/diverged runs (+ n_<status> counts)."""
    metric_cols = [f"{p}{m}" for m, _ in REPORT_METRICS for p in ("best_", "final_")]
    rows = []
    for name, g in runs.groupby("config_name", sort=False):
        counts = {f"n_{s}": int((g["status"] == s).sum()) for s in STATUSES}
        counts["n_runs"] = len(g)
        done = g[g["status"].isin(COMPLETED)]
        for kind, fn in (("mean", lambda c: c.mean()), ("std", lambda c: c.std(ddof=1))):
            row = {"kind": kind, "config_name": name, **counts}
            for c in metric_cols:
                row[c] = float(fn(pd.to_numeric(done[c], errors="coerce").dropna())) if len(done) else math.nan
            rows.append(row)
    return pd.DataFrame(rows)


INT_COLUMNS = ("fold", "seed", "best_step", "n_runs") + tuple(f"n_{s}" for s in STATUSES)


def report_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per-run rows followed by the aggregated rows (the --summary-out CSV).

    Integer columns stay integers in the CSV: seed, best_step and the n_<status> / n_runs counts
    are nullable Int64; the per-run *_val_n_trades values are written as integers too (object
    column: ints on kind=run rows, float means / stds on kind=mean / std rows)."""
    agg = aggregate(runs)
    cols = list(runs.columns) + [c for c in agg.columns if c not in runs.columns]
    table = pd.concat([runs, agg], ignore_index=True).reindex(columns=cols)
    for c in INT_COLUMNS:
        if c not in table.columns:
            continue
        table[c] = pd.to_numeric(table[c], errors="coerce").round().astype("Int64")
    is_run = table["kind"] == "run"
    for c in ("best_val_n_trades", "final_val_n_trades"):
        col = table[c].astype(object)
        col[is_run] = [None if pd.isna(v) else int(round(v)) for v in table.loc[is_run, c]]
        table[c] = col
    return table


def _fmt(mean: float, std: float) -> str:
    if math.isnan(mean):
        return "n/a"
    digits = 1 if abs(mean) >= 100 else 3
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if not math.isnan(std) else f"{mean:.{digits}f}"


def report_markdown(runs: pd.DataFrame) -> str:
    agg = aggregate(runs)
    parts = []
    for name in dict.fromkeys(runs["config_name"]):
        mean = agg[(agg.config_name == name) & (agg.kind == "mean")].iloc[0]
        std = agg[(agg.config_name == name) & (agg.kind == "std")].iloc[0]
        counts = " / ".join(f"{s} {int(mean['n_' + s])}" for s in STATUSES)
        over = "folds x seeds" if "fold" in runs.columns else "seeds"
        lines = [f"### {name} ({counts}; mean ± std over ok/diverged {over})", "",
                 "| metric | best checkpoint | final weights |", "|---|---:|---:|"]
        for m, label in REPORT_METRICS:
            lines.append(f"| {label} | {_fmt(mean['best_' + m], std['best_' + m])} | "
                         f"{_fmt(mean['final_' + m], std['final_' + m])} |")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def report(jobs: list[Job], out="runs", summary_out=None) -> pd.DataFrame:
    runs = collect(jobs, out)
    print(report_markdown(runs), flush=True)
    table = report_table(runs)
    if summary_out:
        Path(summary_out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(summary_out, index=False)
        print(f"\nwrote {summary_out}", flush=True)
    return table


# --- CLI ---------------------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--configs", nargs="+", required=True, help="configs/<name>.yaml ...")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="override every config's seeds")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--out", default="runs")
    p.add_argument("--overwrite", action="store_true", help="rerun completed runs too")
    p.add_argument("--timeout", type=float, default=None, help="per-job timeout in seconds")
    p.add_argument("--summary-out", default=None, help="write the report as CSV here")
    p.add_argument("--report-only", action="store_true", help="only aggregate existing runs")
    p.add_argument("--folds", default=None, help="walk-forward fold set, e.g. configs/folds/wf3.yaml")
    args = p.parse_args(argv)
    configs = load_configs(args.configs)
    if args.folds:
        derived = expand_fold_configs(configs, load_fold_set(args.folds), args.out)
        jobs = expand_jobs(derived, args.seeds)
        if not args.report_only:
            write_fold_configs(derived)
    else:
        for path, cfg in configs:
            if cfg.get("data", {}).get("train_years", 1) != 1:
                print(f"warning: {path.name}: data.train_years is used only with --folds; this run keeps "
                      f"data.train_start = {cfg['data'].get('train_start')}", file=sys.stderr, flush=True)
        jobs = expand_jobs(configs, args.seeds)
    if args.report_only:
        report(jobs, args.out, args.summary_out)
        return 0
    sweep = Sweep(jobs, out=args.out, workers=args.workers, overwrite=args.overwrite, timeout=args.timeout)
    try:
        results = sweep.run()
    except KeyboardInterrupt:
        print("\nsweep interrupted: running jobs terminated and marked failed; rerun the same command "
              "to resume", file=sys.stderr, flush=True)
        return 130
    print()
    report(jobs, args.out, args.summary_out)
    return 1 if any(r["status"] == "failed" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
