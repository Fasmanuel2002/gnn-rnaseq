# Tomorrow: train REGEN on Colab

Short checklist. The full explanations are in `SESSION_2026-12-03.md`.

## 0. Before starting (on your computer)
Put these 3 files in Google Drive, inside a folder called `gnn-data`:
- `brca_tcga_pub2015_clinical_data.tsv`
- `data_mrna_seq_v2_rsem.txt` (142 MB)
- `hallmarks_gsea.csv`

They are on this Mac in `gnn-rnaseq/data/`. They are NOT on GitHub, so Colab can't get them any other way.

## 1. Colab
Runtime -> Change runtime type -> **GPU** (T4 is enough). Then run these cells one by one:

```python
# 1. Code
!git clone https://github.com/Fasmanuel2002/gnn-rnaseq.git
%cd gnn-rnaseq
```
```python
# 2. Libraries (Colab already has torch, pandas, scikit-learn, pyyaml)
!uv pip install --system torch_geometric scikit-survival
# if it says "uv: command not found":  !pip install torch_geometric scikit-survival
```
```python
# 3. Data from Drive
from google.colab import drive
drive.mount("/content/drive")
!mkdir -p data && cp /content/drive/MyDrive/gnn-data/* data/
!ls -lh data
```
```python
# 4. Train
!python training.py
```

## 2. What you will see
- Preprocessing prints, then for each of the 5 folds:
  - `Elastic net Cox ...: X -> Y genes` (**slow**, it runs on the CPU, so be patient)
  - `Hallmark filter: Y -> Z genes`
  - `Number of parameters of REGEN: 6,401`
  - one line per epoch: `fold 1 | epoch 1 | train loss ... | val loss ...`
  - `fold 1 | test loss ... | test WF1 ... | test BalAcc ... | test AUROC ...`
- At the end: the mean ± std of WF1, BalAcc and AUROC, plus how many genes appear in all folds.

## 3. Things to watch
- **It looks frozen at the start of a fold** -> it's the Cox grid search (50 alphas x 5 inner folds). Normal. Wait.
- **`AssertionError: Only N genes`** -> the Hallmark filter left too few genes. Tell Claude the printed numbers.
- **BalAcc = 0.5000 in every fold** -> the model says the same class for everyone. Write it down: it's a finding, and the
  next thing to try is the "flatten" readout (`SESSION_2026-12-03.md`, section 2).

## 4. Compare the priors
In Colab's file panel open `src/config/globalconfig.yaml`, change `prior: none` to `pearson`, run step 4 again, then
`spearman`. Each run saves `results/results_prior_<prior>.json`.

## 5. Before closing Colab
Download the `results/` folder (right click -> Download). **Colab deletes everything when it disconnects.**

Then fill in this table and bring it to the next session:

| prior | WF1 | BalAcc | AUROC | genes per fold |
|-------|-----|--------|-------|----------------|
| none | | | | |
| pearson | | | | |
| spearman | | | | |
