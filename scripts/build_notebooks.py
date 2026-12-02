"""Generate and execute analysis/02_baseline.ipynb and analysis/03_experiments.ipynb (issue #2).

    .venv/bin/python -m scripts.build_notebooks [--out-dir analysis] [--kernel python3]

Run from the repo root. The notebooks' cells are defined here, so the .ipynb files are reproducible:
edit this file, not the notebooks, then rerun. Each notebook is executed with nbclient (kernel
"python3", which jupyter_client maps to the running interpreter) and saved with its outputs; the code
cells call scripts.make_figures, so this also rewrites reports/figures/.
"""
import argparse
import time
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

SETUP = """# Run from the repo root or from analysis/: figures are rebuilt from committed results/ and runs/.
import os
from pathlib import Path
if Path.cwd().name == "analysis":
    os.chdir("..")
import pandas as pd
from IPython.display import Image, display
from scripts import make_figures as mf
pd.set_option("display.width", 200)
pd.set_option("display.precision", 2)
OUT = Path("reports/figures")"""

nb02 = nbf.v4.new_notebook()
nb02.cells = [
    md("""# 02 — Baseline: vanilla DQN (`dqn_baseline`)

Issue #2, *Experiment log and analysis*: learning curves (mean ± std across seeds), val equity curves against buy & hold, action distribution, and the baseline weakness analysis.

- **Config:** `configs/dqn_baseline.yaml` — notebook features, `log_return` reward, positions `[-1, 0, 0.5, 1, 2]`, 300k steps, val eval every 10k steps, seeds 0–4.
- **Data:** train 2025-08-17 → 2026-06-17, val 2026-06-17 → 2026-08-17. **The eval period (2026-08-17 → 2026-09-17) is not used here.**
- Every figure is produced by `scripts/make_figures.py` from committed files (`runs/dqn_baseline/seed*/`, `results/`) and saved to `reports/figures/`. All returns are **excess return vs the market (buy & hold), in %**."""),
    code(SETUP),
    md("""## Non-RL baselines (reference lines)

From `results/baselines_trainval.csv` (mean over 5 seeds). Always flat's val excess equals minus the val market return."""),
    code("""b = mf.load_baselines()
b.assign(**{c: 100 * b[c] for c in ["portfolio_return", "market_return", "excess_return"]})"""),
    md("""## Learning curves

Val excess return of every 10k-step evaluation, per seed (thin) and mean ± std over the 5 seeds; right panel: mean Q value of the training batches."""),
    code("""path, lc = mf.fig_learning_curves(OUT)
display(Image(path))
print(f"evals per seed: {len(lc)}; mean over seeds at the last eval: {lc['val_excess_mean_%'].iloc[-1]:+.1f}%")
print(f"largest jump of the seed-mean between consecutive evals: {lc['val_excess_mean_%'].diff().abs().max():.1f} pp")"""),
    md("""The val curve does not converge: the seed mean jumps by up to about 21 points between consecutive evaluations (printed above), and the band stays wide until the end of training, while the mean Q value is smooth. The training signal is stable; what the policy does on val is not."""),
    md("""## Val equity curves (best checkpoint per seed)

The best checkpoint is the one with the highest val excess among the 30 evaluations, so these curves are **selected on the same window they are drawn on** (W1)."""),
    code("""path, eq = mf.fig_equity_curves(OUT)
display(Image(path))
eq"""),
    md("""## Action distribution on val"""),
    code("""path, act = mf.fig_action_distribution(OUT)
display(Image(path))
act"""),
    md("""Seeds 0–2 are mostly short at their best checkpoint, seeds 3–4 mostly long: the short bias of W2 is real but seed-specific (hypotheses.md, W2 update with 5 seeds). The final weights of the same seeds hold quite different mixes."""),
    md("""## Baseline weakness analysis

Full text with the evidence: `results/hypotheses.md`, W1–W5. The figure below is the compact evidence for **W1 (noisy best-of-30 selection)** and **W4 (drift between best and final weights)**."""),
    code("""path, bf = mf.fig_best_vs_final(OUT)
display(Image(path))
display(bf)
ref = mf._val_ref()
print(f"best checkpoint: {bf['best_val_excess_%'].mean():+.1f} ± {bf['best_val_excess_%'].std():.1f}%  |  "
      f"final weights: {bf['final_val_excess_%'].mean():+.1f} ± {bf['final_val_excess_%'].std():.1f}%  |  "
      f"always flat: {100 * ref['always_flat']:+.1f}%  |  buy & hold: {100 * ref['buy_and_hold']:+.1f}%")"""),
    md("""| | Weakness (hypotheses.md) | Evidence in this notebook | Experiment that tested it (03) |
|---|---|---|---|
| W1 | Best-of-30 selection on val is optimistic | best +22.3 ± 3.3% vs final +5.4 ± 7.9% (printed above) | select checkpoint by val Sharpe (wf3) |
| W2 | Short bias learned from a falling train market (−44% over train) | action distribution: seeds 0–2 mostly short | positions [0, 1], longer history |
| W3 | Overtrading | 278–1,039 trades over 1,464 val hours (table above) | — (lr 1e-3 and dropout cut trades as a side effect) |
| W4 | Instability / drift best → final | final weights lose most of the best checkpoint's edge | Double DQN, Dueling, γ / lr sweep |
| W5 | Memorisation of the one-year train path | train Sharpe 7–12 vs val ≈ 0–2.9 (hypotheses.md) | steps, history, episodes, W9 regularisation |

**Reading:** on the single val window the baseline's final weights (+5.4%) only roughly match always flat (+4.3%); its apparent +22% edge exists only at checkpoints picked on that same window. W6 (walk-forward) later shows that even the single-window ranking of configs does not survive — see `03_experiments.ipynb`."""),
]

nb03 = nbf.v4.new_notebook()
nb03.cells = [
    md("""# 03 — Experiments: one change at a time vs the parent

Issue #2: one comparison table and one plot per experiment group against the parent, **failed experiments included**, the walk-forward and ensemble analysis, and a final summary chart (final agent vs baseline vs non-RL baselines).

- **Unit:** final weights, val excess return vs the market (%), paired with the parent on the same (fold, seed).
- **Two validation set-ups** (hypotheses.md W6): the *single* val window 2026-06-17 → 08-17 (5 seeds) and the walk-forward *wf3* folds (val 2026-02-17 → 04-17, 04-17 → 06-17, 06-17 → 08-17; each trains on the year before; 5 or 15 seeds).
- Sources: `results/experiments.csv` (from `scripts/collect_results.py`), `results/w8_common_span.csv`, `results/walkforward_wf3.csv`, `results/baselines_trainval.csv`. **The eval period is not used.**"""),
    code(SETUP),
    md("""## Aggregate table (all configs)

`results/experiments_agg.csv`: mean ± std per config, and Δ vs the parent (paired mean, number of pairs, pairs where the child beats the parent)."""),
    code("""agg = pd.read_csv("results/experiments_agg.csv")
cols = ["fold_set", "config_name", "parent", "group", "change", "n_runs",
        "final_val_excess_return_mean", "final_val_excess_return_std",
        "delta_final_val_excess_return_mean", "delta_final_val_excess_return_n_beat",
        "delta_final_val_excess_return_n_pairs", "final_val_n_trades_mean", "final_sharpe_gap_mean"]
t = agg[cols].copy()
for c in ["final_val_excess_return_mean", "final_val_excess_return_std", "delta_final_val_excess_return_mean"]:
    t[c] = 100 * t[c]
t"""),
    md("""## Experiment groups

One figure per `group`: every child against its own parent. Grey points are single (fold, seed) pairs, the diamond is the paired mean, the right-hand label gives the number of pairs where the child beats the parent and the verdict recorded in hypotheses.md where there is one. W8's observation-window children are compared on the **common val span** (pre-declared measurement amendment), every other child on the full span."""),
    code("""groups = mf.experiment_groups()
group_tables = {}
for g in groups:
    path, tab = mf.fig_experiment_group(g, OUT)
    group_tables[g] = tab
    print(f"### group: {g}")
    display(Image(path))
    display(tab)"""),
    md("""**What the groups say** (numbers from the tables above; verdicts from hypotheses.md):

- **algo** — Double DQN loses to the baseline on every seed (0/5, W4 not supported). Dueling wins 5/5 on the single window but only 3/15 under wf3: the single-window ranking does not survive walk-forward (W6).
- **hparam** — on the single window no child beats `dqn_dueling` on average; lr 3e-4 and γ 0.95 lose on every seed. Under wf3, γ 0.999 (10/15) and lr 1e-3 (11/15) beat `dqn_dueling`; weight decay 1e-4 is an exact no-op (45 ties).
- **training** — random sub-episodes (168 h, 720 h) lose on every seed; longer history and 100k steps do not help on the single window. Under wf3, positions [0, 1] beats `dqn_dueling` in 13/15 pairs; selecting by Sharpe leaves the final weights unchanged (0/15 = ties).
- **arch** — observation windows (W8) are rejected: 15/45 and 16/45 pairs on the common span. Smaller networks lose (19/45). Dropout 0.2 is the only child better than its parent on single seeds (28/45) but fails the vote-ensemble criterion, so W9 calls it *memorisation only*."""),
    md("""## Walk-forward summary (wf3)

Final-weight val excess per config, per fold (points = seeds, diamond = mean), against always flat for that fold (dashed) and buy & hold (dotted, 0)."""),
    code("""path, wf = mf.fig_walkforward(OUT)
display(Image(path))
flat = mf.wf3_always_flat()
print("always flat per fold (%):", (100 * flat).round(1).to_dict(), f"mean {100 * flat.mean():+.1f}%")
wf"""),
    md("""The folds disagree: always flat ranges from −9.1% (fold 1, market up) to +12.4% (fold 2, market down). No config's mean is above always flat in all three folds, and the seed spread inside every config is larger than the gaps between configs. Only dropout 0.2 has a positive mean over all folds × seeds, and it is below always flat's fold mean (+2.5%)."""),
    md("""## Ensembles vs single seeds (W7)

Fold-mean excess (mean over the 3 wf3 folds) of each single seed and of the 5- and 10-seed ensembles of final weights, mean-Q and majority vote. Disjoint seed sets: s0-4, s5-9, s10-14; s5-14 is the 10-seed ensemble."""),
    code("""path, ens = mf.fig_ensembles(OUT)
display(Image(path))
ens"""),
    md("""- **`dqn_baseline`**: the +17.0% mean-Q ensemble of seeds 0–4 does not replicate: the disjoint seed sets give −11.4% and −14.9%, and the 10-seed ensemble −20.0% (W7 not supported for the baseline).
- **Dueling + γ 0.999**: all four vote ensembles are above always flat's fold mean (+2.5%): +5.0 / +11.1 / +9.2 / +6.0%, while its single seeds average −1.9%. This is why it is the **current leading candidate** (hypotheses.md, final-confirmation protocol) — still only modestly above always flat.
- **Dropout 0.2** (W9): its vote ensembles are +4.0 / +17.8 / +1.3 / +4.5%, higher than the parent in only 1 of 4 seed sets."""),
    md("""## Final summary

`dqn_baseline` vs the leading candidate (Dueling + γ 0.999, vote ensemble of final weights) vs the non-RL baselines. Left: single val window (non-RL baselines from `results/baselines_trainval.csv`). Middle: wf3 fold mean (random and MA crossover were not run on wf3). Right: the eval slot, filled **only** once the single final evaluation (`src.run_eval`) has completed: `eval/eval_log.json` with status *complete* plus `evaluation_results.csv`, `baseline_buy_and_hold.csv` and `baseline_always_flat.csv` (mean ± std of `excess_return` over the episodes). Until then it shows *pending*."""),
    code("""path, summary = mf.fig_final_summary(OUT)
display(Image(path))
summary"""),
    md("""**Conclusions so far (val only):**

- No configuration's single seeds reliably beat always flat; the spread across seeds (std of final val excess per config: about 7.5–21 points on wf3, 4–25 on the single window) is as large as any effect we measured.
- The leading candidate's vote ensembles reach +7.8% on the wf3 fold mean (mean of the 4 seed sets, printed above) vs +2.5% for always flat and −6.2% for the baseline's single seeds. wf3 has been used for many comparisons, so this is selection, not a test: the candidate still has to pass the pre-declared confirmation folds (cf3) before the one-shot eval.
- **Eval: pending** — run once at the end, with the final agent and the notebook's unmodified `evaluate_agent`."""),
]

META = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}}
NOTEBOOKS = {"02_baseline": nb02, "03_experiments": nb03}


def build_and_execute(out_dir: Path = Path("analysis"), kernel: str = "python3", timeout: int = 600) -> None:
    """Write both notebooks, execute them top to bottom (cwd = repo root) and save the outputs.

    Executing them also rewrites reports/figures/ through scripts.make_figures.
    Raises nbclient's CellExecutionError if any cell fails.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        nb.metadata.update(META)
        t = time.time()
        NotebookClient(nb, kernel_name=kernel, timeout=timeout,
                       resources={"metadata": {"path": str(Path.cwd())}}).execute()
        path = out_dir / f"{name}.ipynb"
        nbf.write(nb, path)
        n_code = sum(c.cell_type == "code" for c in nb.cells)
        n_err = sum(o.output_type == "error" for c in nb.cells if c.cell_type == "code" for o in c.outputs)
        print(f"{path}: executed {n_code} code cells, errors={n_err}, {time.time() - t:.1f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=Path("analysis"))
    ap.add_argument("--kernel", default="python3")
    a = ap.parse_args(argv)
    build_and_execute(a.out_dir, a.kernel)


if __name__ == "__main__":
    main()
