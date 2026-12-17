# Feedback: why REGEN struggles and how to improve it (2026-12-17)

## 1. Is it overfitting because there is not much data?

**Partly yes, but that is not the whole story.**

Evidence of overfitting (training curves in `RESULTS_2026-12-17.md`):
- Train loss keeps falling while validation loss rises. Fold 1 (Pearson, 60 months): train loss 1.28 → 0.59,
  validation loss gets worse after ~epoch 60 (1.17 → 1.35). The model memorises the training patients.
- The model is large for the data: 5,665 parameters and 300 genes, learned from ~577 patients per fold, but only
  ~57 deaths (60 months) or ~84 (all months). What the model really learns from is the deaths.

Why overfitting is not the whole explanation:
- **The Logistic Regression scores about the same** (AUROC 0.55–0.60), and it is a much simpler, regularised model.
  If overfitting were the main problem, the simpler model would do clearly better. It does not, so the limit is the
  weak signal in the data itself.
- Two things make that signal weaker:
  - **Short follow-up.** With 60 months, 538 of 724 "alive" patients are really unknown, so the label is noisy.
  - **Few events.** 79 deaths is very few for any model with 300 genes.
- **Selecting the best epoch adds noise.** The validation set has only 6–10 deaths, so early stopping is close to random.

**For the defence:** "REGEN overfits because of the small number of events. But the linear baseline reaches the
same performance, so the main limit is the weak prognostic signal and the noisy, censored label, not only the model."

How to prove it instead of guessing:
1. **Learning curve.** Train on 25 / 50 / 75 / 100% of each training fold and look at the test AUROC.
   If it keeps rising, more data would help. If it is flat, the limit is the signal and the label.
2. **A smaller model.** Try 50 genes instead of 300, and a smaller `hidden_dim`. If the test AUROC stays the same
   but the train/validation gap shrinks, the extra capacity was only memorising.
3. **Stop on validation loss, or train for a fixed number of epochs,** instead of stopping on validation AUROC.

## 2. How to improve REGEN

Ordered by expected gain. Discuss with your professor first: these change the thesis design.

### 2.1 Change the dataset or endpoint (biggest expected gain)

| Option | Patients | Why it helps | Cost |
|---|---|---|---|
| **TCGA BRCA PanCancer Atlas** (`brca_tcga_pan_can_atlas_2018`, cBioPortal) | ~1,080 | About 30% more patients, same RNA-seq platform. Its curated clinical data (TCGA-CDR, Liu et al., *Cell* 2018) has **PFI (progression-free interval)**; as far as I recall, that paper advises PFI over OS for BRCA because of short follow-up. PFI has many more events than death. | Low: same preprocessing, swap the files |
| **METABRIC** (`brca_metabric`, cBioPortal) | ~1,900 | Long follow-up (well over 10 years) and many more deaths. Fixes the real problem: too few events and censored "alive" labels. | Medium: **microarray**, not RNA-seq, so it can't be mixed with TCGA. Use it as its own cohort, or train on one and test on the other. |
| **SCAN-B** (GSE96058, GEO) | ~3,000 | Largest breast-cancer RNA-seq cohort with survival data | Medium/high: GEO download, different processing |

**Recommendation:** keep TCGA as the faithful REGEN reimplementation, and add **METABRIC as external validation**.
Training on one cohort and testing on another is much stronger evidence than 5-fold CV on 803 patients.

### 2.2 Use the censored data properly (fixes the label problem)

538 of 724 "alive" patients are really unknown, and a binary label throws that information away. A **Cox loss**
(DeepSurv style, as in the UPSA thesis) uses each patient's follow-up time correctly: a patient alive at 20 months
counts as "survived at least 20 months", not as "survived".
**Cost:** it moves away from the REGEN paper, which is binary. Present it as an extension:
"REGEN as published", then "REGEN with a survival loss".

### 2.3 Check that REGEN works at all, on a task with strong signal

Train REGEN to predict the **PAM50 subtype** (Luminal A/B, HER2, Basal); expression predicts subtype very well.
- If REGEN does well there, the model is fine and the survival problem is the data.
- If REGEN loses to logistic regression even there, the problem is the model or the training.

Cheap, and a clear argument for the defence.

### 2.4 Reduce overfitting (smaller gains, cheap)

- **Fewer genes** (50–100 instead of 300) and a smaller `hidden_dim`.
- **Stop on validation loss**, or train for a fixed number of epochs, instead of stopping on validation AUROC.
- **Repeated CV** (5×5 with different seeds), so the mean ± std aren't one lucky split.
- **A knowledge-based prior** (PPI from STRING, which the REGEN paper uses). Pearson and Spearman come from the same
  small data; a PPI graph adds information from outside your patients, which is what helps with little data.

## 3. Suggested order

1. **PAM50 sanity check.** About a day; tells you whether the model works.
2. **Switch to the PanCancer Atlas cohort with PFI.** Same pipeline, more patients and more events.
3. **Add METABRIC as an external test cohort.**
4. **Add the Cox loss as your extension.**

Caveat: the cohort sizes are from memory, so check them on cBioPortal and GEO before committing to one. The number of
PFI events in the PanCancer Atlas data has not been checked yet.
