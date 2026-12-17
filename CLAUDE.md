# gnn-rnaseq

Thesis project: reimplement **REGEN** (Boulougouri, Nallapareddy, Vandergheynst, bioRxiv 2026, "Learning gene interactions from tabular gene expression data using Graph Neural Networks", github.com/mariaboulougouri/REGEN) on TCGA BRCA (`brca_tcga_pub2015`, cBioPortal).

REGEN: genes = nodes, log2 expression = node features. A linear embedding produces a kNN graph rebuilt every forward pass, optionally weighted by a prior adjacency (Pearson/Spearman/PPI/CPDB), followed by a GCN classifier. Binary target: vital status. Evaluation: stratified 5-fold, BCE loss, Weighted F1 + Balanced Accuracy.

`README.md` is the user-facing overview (layout, how to run). Results and judge reports go in `reports/<date>/`. Keep them in sync when the pipeline changes.

## Your role
The user asked Claude to be their **judge/reviewer** for the gene-selection and modelling code. Review critically and point out real problems, not just approve. The user writes the experiment code (`notebooks/main.ipynb`) themselves.

## Commands
- Python 3.13, managed with `uv`. Deps: pandas, scikit-learn, scikit-survival, matplotlib.
- Tests: `uv run --with pytest pytest tests`
- Tests/checks: `./init.sh` (uv only, never pip). torch 2.15 has no Intel-Mac wheel, so on this Mac use `uv run --no-sync --with pytest pytest tests` (torch test skipped) or a throwaway env: `uv run --no-project --python 3.12 --with "torch==2.2.2" --with "numpy<2" --with torch_geometric --with pandas --with scikit-learn --with scikit-survival --with pytest pytest tests`.
- Pipeline: `Preprocess("data/brca_tcga_pub2015_clinical_data.tsv", "data/data_mrna_seq_v2_rsem.txt").run_pipeline()` → 803 × (Patient ID, label, Overall Survival (Months), genes after the median filter)
- Scripts live in `scripts/` and run as modules from the repo root, so `src` and the config paths resolve: `uv run --no-sync python -m scripts.<name>`. `--no-sync` keeps the local CUDA torch (2.14.1+cu130; 2.15 has no Windows CUDA wheel).
- Training: `uv run --no-sync python -m scripts.training`. Only `main()`; settings in `src/config/globalconfig.yaml`. Per fold: 90/10 train/val → elastic-net Cox → Hallmark filter → prior (none/pearson/spearman) → REGEN. Writes `results/results_prior_<prior>.json` and `Best_CheckPoint_model_fold<k>.pt`.

## Layout
- `data/`: gitignored. Clinical TSV, RSEM matrix (142 MB, copied from the user's earlier UPSA thesis repo), `hallmarks_gsea.csv` (MSigDB Hallmarks, symbol-based CSV: name, url, genes...).
- `src/dataset/preprocessing.py`: class `Preprocess` (drop clinical columns, keep Primary, label, load/transpose RSEM, zero filter, mean filter, log2(x+1)).
- `src/dataset/hallmarks.py`: `load_hallmarks`, `hallmark_filter` (keep genes in any Hallmark, order preserved).
- `src/dataset/gene_selection.py`: `elastic_net_cox_genes` (Coxnet, alpha by inner-CV C-index, asserts survival time not in X).
- `src/dataset/graph_init.py`: `correlation_prior` (|Pearson|/|Spearman| on training patients, NaN→0; "none" = all ones).
- `src/model/REGEN.py`: REGEN (shared Linear(1,d) → per-patient kNN graph × prior → DenseGCNConv → mean pool → logit).
- `src/dataset/dataset.py` (`GeneExpressionDataset`), `src/dataset/dataloaders.py` (`create_dataloaders`).
- `src/utils/`: `train_val_test_fn.py` (`train_function`, `validation_function`, `test_function`), `early_stopping.py` (user's `EarlyStopping`, copied from their repo), `metrics.py` (`report_results`).
- `src/dataset/survival.py` (`censor_at_months`, `survival.months` in the config: 60 or null), `src/utils/kaplan_meier.py` (`k_m_surv`, KM + log-rank per test fold).
- `scripts/`: `training.py` (REGEN), `python_training_logistic.py` (elastic-net logistic regression baseline, same folds/genes), `compare_results.py` (tables from `results/months_all` and `results/months_60`), `plot_tensorboard.py`, `diagnose_runs.py`. Only `main()` in each.
- `notebooks/`: `main.ipynb` (the user's experiments), `try.ipynb`; first cell does `os.chdir("..")`.
- `docs/sessions/`: dated teaching notes (`SESSION_<date>.md`), `TOMORROW.md`. `reports/<date>/`: results reports with figures.
- `tests/` was deleted by the user on 2026-12-17 (commit 83de59e); `./init.sh` currently runs no tests.

## Decisions (and why)
- Clinical: keep only Patient ID, Sample ID, Sample Type, Overall Survival Status (→ `label`, 1 = deceased), and Overall Survival (Months) (Cox target only). Everything else is dropped; the paper uses expression only, and the follow-up/outcome columns would leak the label.
- Zero filter at **1%** (paper), not the 80% from the user's UPSA code.
- "media count 50" = **median** RSEM ≥ 50 before log (user switched from mean to median, 2026-12). The user's addition, not in the paper.
- Duplicate gene symbols (9): keep first.
- Gene selection: **elastic-net Cox** (`CoxnetSurvivalAnalysis`, l1_ratio 0.5), the user's choice instead of the paper's Lasso-SVC. Rationale: it handles censoring, and elastic net keeps correlated genes so REGEN has interactions to learn. Plain per-gene C-index ranking was rejected; it is allowed only as a pre-filter inside folds.
- Hallmarks = **gene filter** after Cox (user's professor, 2026-12-03), NOT an edge prior. Pipeline per fold: elastic-net Cox → Hallmark filter → REGEN. Edge priors are now none / Pearson / Spearman (|corr|, training patients only, as in official REGEN).
- Training: 10% stratified validation split of each training fold for early stopping (patience 10, 50 epochs, Adam + cosine LR), BCE with pos_weight = n_neg/n_pos, threshold fixed 0.5 (not tuned on test, unlike the official repo).

## Review checklist (what to judge against)
1. Anything that uses label or survival time (selection, alpha tuning, scaling) runs inside each outer fold, on the training split only.
2. Alpha is chosen by inner-CV C-index, never by test-fold scores.
3. `l1_ratio < 1`.
4. Survival time/status are the target only, never in X.
5. The selection rule is the same in every fold; selected genes are saved per fold and their stability is reported.
6. Lasso-SVC and Cox use the same `StratifiedKFold(5, shuffle=True, random_state=42)` folds.
7. The Hallmark filter runs on each fold's Cox genes, order preserved, with counts reported; the correlation prior uses training patients only.
8. The thesis states the mismatch between a survival-objective selector and the binary classifier.

## Known data facts
- 818 clinical rows. TCGA-BH-A1ES has a Metastasis sample, which is dropped. 816 samples have both clinical data and RNA-seq. Labels: 697/119.
- TCGA-E9-A245 has NaN survival time and must be dropped. 12 patients have time = 0 (all living); recommended to drop them too, giving 803.
- Hallmarks: 50 sets, 4,384 genes. 117 don't match because they were renamed after 2015 (fix: Entrez GMT, matching on `Entrez_Gene_Id`). 3,621 of the 13,267 filtered genes (27%) have edges. A full matrix is ~1.4 GB.

## Open issues (as of 2026-12-03)
- Fixed 2026-12-03: survival-time leak in `main.ipynb` cell 3, broken test (`eliminate_low_mean_genes` renamed), Hallmark adjacency removed.
- With no prior and mean pooling, REGEN is invariant to which gene has which value (shared embedding); same as official default. Consider flatten pooling or state it in the thesis.
- Not built yet: Lasso-SVC baseline, MLP/GCN baselines, Entrez Hallmark matching, GSEApy enrichment, Integrated Gradients.

## Code style (match it)
- The user's reference is github.com/Fasmanuel2002/Paper-Reimplementations (05 and 06 folders). Copy it: `train_function`/`validation_function`/`test_function` in `utils/train_val_test_fn.py`, one parameter per line, `#Comment` without a space, short docstrings, blank lines between statements, `main()`-only entry script with a YAML config. Read their files, don't guess the style.
- Classes/functions with `name : type` hints (space before the colon) and triple-quoted docstrings.
- Print shapes and counts at each step (`print(f"...: {a} -> {b} genes")`).
- Keep `TextToCsv` as is; it was written by the user.
