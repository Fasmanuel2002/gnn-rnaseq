# gnn-rnaseq
Research in GNN's for RNA Seq: a reimplementation of **REGEN** (Boulougouri, Nallapareddy, Vandergheynst, 2026,
"Learning gene interactions from tabular gene expression data using Graph Neural Networks") on TCGA BRCA
(`brca_tcga_pub2015`, cBioPortal), predicting vital status from gene expression.

## Repository layout

```
gnn-rnaseq/
├── src/
│   ├── config/globalconfig.yaml   # every setting of the experiments
│   ├── dataset/                   # preprocessing, survival censoring, Hallmark filter, Cox gene selection, priors, Dataset
│   ├── model/REGEN.py             # the REGEN model
│   └── utils/                     # train/val/test functions, early stopping, metrics, Kaplan-Meier
├── scripts/                       # the programs you run
│   ├── training.py                # REGEN, 5-fold cross-validation
│   ├── python_training_logistic.py# elastic-net logistic regression baseline (same folds and genes)
│   ├── compare_results.py         # comparison tables of all the models
│   ├── plot_tensorboard.py        # training curves from the TensorBoard logs
│   └── diagnose_runs.py           # patients per split and TensorBoard run check
├── notebooks/                     # experiments (main.ipynb, try.ipynb)
├── reports/<date>/                # results reports with tables and figures
├── docs/sessions/                 # notes of every work session
├── data/                          # not in git: clinical TSV, RNA-seq matrix, Hallmarks CSV
├── results/                       # not in git: results json + Kaplan-Meier figures
└── runs/                          # not in git: TensorBoard logs
```

## Setup

Python 3.13 with [uv](https://docs.astral.sh/uv/):

```
uv sync
```

Put the data files in `data/` (paths in `src/config/globalconfig.yaml`).

## How to run

Run every script from the repository root, as a module:

| What | Command |
|---|---|
| REGEN | `uv run python -m scripts.training` |
| Logistic regression baseline | `uv run python -m scripts.python_training_logistic` |
| Comparison tables | `uv run python -m scripts.compare_results` |
| Training curves | `uv run python -m scripts.plot_tensorboard runs/<run> <output.png>` |
| TensorBoard | `uv run tensorboard --logdir runs` |

The experiment is chosen in `src/config/globalconfig.yaml`:

```yaml
data:
  results_dir: results/months_60   # results/months_all for the full follow-up
survival:
  months: 60                       # 60 = 5-year label, null = full follow-up
model:
  prior: pearson                   # none | pearson | spearman
```

## Latest results

See [`reports/2026-12-17/RESULTS_2026-12-17.md`](reports/2026-12-17/RESULTS_2026-12-17.md).
