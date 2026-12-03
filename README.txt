================================================================================
 gnn-rnaseq  -  What we built, and WHY each step exists
================================================================================

How to read this file
---------------------
1. Start with "THE BIG PICTURE" (section 1). If you only read one part, read that.
2. Every step after that answers the same 4 questions:
      WHAT   - what the step does
      WHY    - the reason (from the paper, or from good practice)
      NUMBERS- what it did to OUR data (real numbers from your BRCA files)
      CODE   - where it lives, so you can open it and follow along
3. Words in CAPITALS like LEAKAGE or CENSORING are explained in the GLOSSARY
   at the end (section 9).
4. Section 8 lists what is NOT done yet and the problems I found as your judge.


--------------------------------------------------------------------------------
 1. THE BIG PICTURE
--------------------------------------------------------------------------------

Goal of the thesis:
  Reimplement REGEN (Boulougouri et al., bioRxiv 2026, "Learning gene
  interactions from tabular gene expression data using Graph Neural Networks")
  on TCGA breast cancer (BRCA) data.

What REGEN does, in one sentence:
  Each PATIENT becomes a small graph: every GENE is a node, its expression value
  is the node's feature, and the model LEARNS which genes should be connected
  while it learns to predict if the patient is alive or deceased.

Analogy:
  Think of each patient as a city map. Genes are the buildings. We know how
  "big" each building is (expression), but nobody gave us the roads. REGEN
  draws the roads itself (kNN graph), and keeps the roads that help it guess
  the patient's outcome. At the end, the roads it drew ARE the gene
  interactions we want to study.

The full pipeline (where each box is a section below):

   clinical .tsv  -----> [2] keep only label + IDs + survival time
                                   |
   RNA-seq .txt   -----> [3] clean genes: zeros, low median, log2(x+1)
                                   |
                         803 patients x all filtered genes
                                   |
             for each of the 5 folds (80% train / 20% test):
                                   |
                         10% of train -> validation (early stopping)
                                   |
                         [5] elastic-net Cox picks the genes   (uses the label)
                                   |
                         [6] Hallmark filter keeps only Hallmark genes (nodes)
                                   |
                         [7] REGEN trains and predicts alive / deceased
                             (edge prior: none / Pearson / Spearman)
                                   |
                         enrichment on learned clusters (interpretation, later)

  Details of [7] and of the 2026-12-03 changes: SESSION_2026-12-03.md

  Rule to remember: anything that LOOKS AT THE LABEL (alive/deceased or
  survival time) must happen INSIDE the fold, on the training part only.
  Anything that does NOT look at the label (zero filter, median filter, log2,
  Hallmark filter) can be done once, on everything.


--------------------------------------------------------------------------------
 2. CLINICAL DATA: which columns to keep
--------------------------------------------------------------------------------

WHAT
  The clinical file has 110 columns. We drop 106 and keep:
     Patient ID, Sample ID      -> to join with the RNA-seq file
     Sample Type                -> to keep only "Primary" tumors
     Overall Survival Status    -> becomes the LABEL (1 = deceased, 0 = living)
     Overall Survival (Months)  -> survival TIME, needed later by Cox
  and we create a new column "label".

WHY
  In the paper, the model's input is ONLY gene expression. The clinical table
  gives one thing: the label. So age, stage, ER/PR/HER2, treatment... are not
  inputs in REGEN.
  Some columns are dangerous, not just useless: "Days to Last Followup",
  "Disease Free Status", "Person Neoplasm Status" basically tell you the answer.
  Using them as features = LEAKAGE.

NUMBERS
  818 rows x 110 columns.
  1 patient (TCGA-BH-A1ES) has 2 samples: a Primary and a Metastasis.
  We keep the Primary only -> 817 primary tumors.
  Note: "Staging System" appears twice in the file; pandas renames the second
  one to "Staging System.1".

CODE
  src/dataset/preprocessing.py  ->  Preprocess.COLUMNS_TO_DROP
                                     Preprocess.drop_columns()


--------------------------------------------------------------------------------
 3. RNA-SEQ PREPROCESSING (the genes)
--------------------------------------------------------------------------------

File: data/data_mrna_seq_v2_rsem.txt (copied from your UPSA thesis repo).
It is RSEM-normalized expression, genes in rows, samples in columns.
(I checked: the clinical file is byte-identical to the UPSA one, so this
expression file belongs to the same study.)

Step 3.1  Load and flip
  WHAT    Remove the Entrez_Gene_Id column, flip the table so that
          rows = samples, columns = genes.
  WHY     Machine learning libraries expect one row per patient.
  NUMBERS 20,440 genes. 9 gene names appear twice (8 of them are literally the
          same gene twice). We keep the first copy -> 20,431 genes, 817 samples.

Step 3.2  Keep only samples that also have clinical data
  NUMBERS 816 samples remain (one primary tumor has no RNA-seq).

Step 3.3  Eliminate genes with too many zeros
  WHAT    Drop a gene if it is 0 in MORE than 1% of patients.
  WHY     This is exactly what the paper does. A gene that is almost always 0
          carries no information and makes the math unstable.
          (Your UPSA code used 80%. We use 1% because we are copying the paper.
          You can change it: eliminate_zero_genes(df, threshold=0.8).)
  NUMBERS 20,431 -> 14,471 genes.

Step 3.4  Eliminate genes with low median ("media count 50")
  WHAT    Drop a gene if its MEDIAN RSEM value across patients is below 50.
  WHY     Very lowly expressed genes are mostly noise.
          This step is YOUR addition; the paper does not have it.
          You switched it from mean to median (eliminate_low_median_genes).
  NUMBERS 14,471 -> 13,267 genes was with the MEAN; the median keeps fewer
          genes (it prints the new number when you run it).

Step 3.5  log2(x + 1)
  WHAT    Every value becomes log2(value + 1).
  WHY     Raw expression is very skewed (a few genes in the 100,000s, most in
          the 10s). The log squeezes it so big genes don't dominate.
          The "+1" avoids log(0), which is minus infinity.
  NUMBERS Values now go from 0 to about 20.

Output of the whole pipeline
  One table: 816 rows x 13,270 columns
     Patient ID | label | Overall Survival (Months) | 13,267 genes ...
  Labels: 697 living, 119 deceased  (about 15% deceased -> IMBALANCED).
  That is why the paper reports Weighted F1 and Balanced Accuracy, not plain
  accuracy: a model that always says "alive" would get 85% accuracy and be
  useless.

CODE
  Preprocess(clinical_path, mrna_path).run_pipeline()
  src/dataset/preprocessing.py -> load_mrna, eliminate_zero_genes,
                                  eliminate_low_median_genes


--------------------------------------------------------------------------------
 4. DATA PROBLEMS YOU MUST HANDLE BEFORE COX
--------------------------------------------------------------------------------

  - 1 patient (TCGA-E9-A245, deceased) has NO survival time  -> must drop.
  - 12 patients have survival time = 0.0, all "living". Cox accepts them but
    learns nothing from them. For REGEN's alive/deceased label they are weak:
    "alive" with zero follow-up. My recommendation: drop them too and say so
    in the thesis.   816 -> 803 patients.

        df = df[df["Overall Survival (Months)"] > 0]   # drops both cases


--------------------------------------------------------------------------------
 5. GENE SELECTION: ELASTIC-NET COX  (your decision)
--------------------------------------------------------------------------------

WHAT
  Fit a Cox survival model with elastic-net penalty on the training patients.
  The genes with a coefficient that is not zero are the "selected genes".
  These become REGEN's nodes.

WHY NOT what the paper does?
  The paper uses a linear SVM with Lasso on the alive/deceased label. That
  label has a hidden problem: "alive" mixes people followed for 10 years with
  people followed for 3 months (CENSORING). Cox uses the survival TIME and
  handles censoring correctly, so it gets more out of the same 119 deaths.
  -> This is your thesis contribution / ablation. Compare against Lasso-SVC
     on the same folds.

WHY elastic net and not pure Lasso?
  Lasso, when two genes are correlated, keeps ONE and throws the other away.
  But REGEN wants to learn INTERACTIONS between genes - if you throw away the
  partner, there is no interaction left to find. Elastic net keeps correlated
  genes together.  l1_ratio = 0.5 (must be < 1, or it is just Lasso).

WHY NOT "rank each gene by its C-index and keep the best"?
  (We discussed this.) Three reasons:
   1. A Cox model with ONE gene gives the same C-index as the raw gene itself.
      The Cox fit adds nothing.
   2. Testing 13,000 genes, the top ones are partly LUCKY (winner's curse).
   3. It picks genes that are good ALONE, and misses genes that matter
      TOGETHER - which is exactly what REGEN is supposed to discover.
  Acceptable only as a pre-filter before elastic net, inside the fold.

HOW it must be done (the rules I will judge you on)
  1. Everything inside each of the 5 outer folds, on the TRAINING part only.
  2. Alpha (penalty strength) chosen by inner cross-validation C-index on the
     training part. Never by looking at the test fold.
  3. StandardScaler INSIDE the pipeline (so it learns mean/std from training
     only).
  4. Survival time and status are the TARGET, never a FEATURE.
  5. Same rule in every fold for "selected" (non-zero coefficients).
  6. Save the selected genes per fold and report the overlap across folds
     (stability). With 119 deaths, expect variation - that is a finding.
  7. Same folds (StratifiedKFold, random_state=42) for Cox and Lasso-SVC.
  8. In the thesis, say that you select with a survival objective but REGEN
     is a binary classifier, and why that is OK.

CODE
  main.ipynb, cell 7 (your code). See section 8 for the problems in it.


--------------------------------------------------------------------------------
 6. HALLMARK PATHWAYS: a gene FILTER (changed 2026-12-03)
--------------------------------------------------------------------------------

CHANGE
  Before, the Hallmarks were the edge prior (a gene x gene 0/1 matrix).
  After talking with your professor they are now a SECOND GENE FILTER:
      elastic-net Cox -> Hallmark filter -> REGEN
  The old hallmark_adjacency() is deleted. The edge priors are now the
  paper's statistical ones: none / Pearson / Spearman (see the session file).

WHAT
  Keep a Cox-selected gene only if it is in at least one of the 50 MSigDB
  Hallmark sets. The order of the genes is kept.

WHY
  Hallmark genes are well-studied cancer genes, so the nodes of REGEN are
  genes you can interpret and defend. It does not look at the label, so it
  cannot leak.

NUMBERS
  50 sets, 4,384 unique genes. 117 do not match because they were RENAMED
  after 2015 (e.g. CCN1 used to be CYR61). Fix later: Entrez-ID version.
  Only ~27% of our filtered genes are in any Hallmark, so expect the filter
  to remove most Cox genes. The script prints "Hallmark filter: X -> Y".

CODE
  src/dataset/hallmarks.py -> load_hallmarks(path), hallmark_filter(sets, genes)


--------------------------------------------------------------------------------
 7. FILES
--------------------------------------------------------------------------------

  data/                                (gitignored, never committed)
    brca_tcga_pub2015_clinical_data.tsv
    data_mrna_seq_v2_rsem.txt          142 MB
    hallmarks_gsea.csv
  src/dataset/preprocessing.py         clinical + RNA-seq pipeline
  src/dataset/hallmarks.py             Hallmark loading + gene filter
  src/dataset/gene_selection.py        elastic-net Cox gene selection
  src/dataset/graph_init.py            Pearson / Spearman edge prior
  src/model/REGEN.py                   the REGEN model
  src/dataset/dataset.py, dataloaders.py   torch Dataset + DataLoaders
  src/utils/                           train/val/test functions, EarlyStopping, results
  src/config/globalconfig.yaml         all hyper-parameters (prior, k, lr, ...)
  training.py                          only main(): 5-fold CV training (Colab)
  tests/test_preprocessing.py          small tests (filters, Hallmarks, prior, Cox)
  tests/test_model.py                  REGEN forward/backward (needs torch)
  main.ipynb                           your experiments (Cox selection)
  SESSION_2026-12-03.md                notes of the 2026-12-03 session
  CLAUDE.md                            context for Claude in future sessions

  Run the tests:
      ./init.sh


--------------------------------------------------------------------------------
 8. NOT DONE YET + PROBLEMS FOUND (judge report)
--------------------------------------------------------------------------------

  FIXED 2026-12-03 (see SESSION_2026-12-03.md):
    - LEAKAGE: X kept "Overall Survival (Months)" (main.ipynb cell 3).
      Now dropped, and elastic_net_cox_genes() refuses it with an assert.
    - Broken test after the mean -> median rename.
    - Zero-time patients and the NaN-time patient are dropped (803 left).
    - Selected genes are saved per fold (results/*.json) with stability.

  Still open:
    - main.ipynb cell 7 uses n_splits=2; training.py uses the real 5 folds.
    - With prior "none", REGEN cannot tell genes apart (shared embedding +
      mean pooling). Same as the paper's default. Say it in the thesis or
      add flatten pooling.

  Not implemented:
    - Lasso-SVC baseline (the paper's selector) for the comparison.
    - MLP / static-GCN baselines.
    - Entrez-based Hallmark matching (117 renamed genes).
    - Enrichment analysis (GSEApy) and Integrated Gradients.


--------------------------------------------------------------------------------
 9. GLOSSARY
--------------------------------------------------------------------------------

  RSEM          A method that turns RNA-seq reads into gene expression numbers.
                Our raw values are RSEM-normalized.
  log2(x + 1)   Compresses big numbers: 1 -> 1, 1023 -> 10, 1,048,575 -> 20.
  LABEL         What we predict. Here: 1 = deceased, 0 = living.
  FOLD / CV     Split patients into 5 groups; train on 4, test on 1; repeat 5
                times. "Stratified" = each group keeps ~15% deceased.
  LEAKAGE       When information about the answer sneaks into training (e.g.
                choosing genes using the test patients, or using survival time
                as a feature). Makes results look better than they really are.
  CENSORING     A patient is "alive at last check" - we don't know when (or if)
                they died later. Cox handles this; a simple alive/dead label
                does not.
  COX MODEL     Survival model: estimates how each gene raises or lowers the
                risk of death over time.
  C-INDEX       For random pairs of patients: does the model give higher risk
                to the one who died first? 0.5 = coin flip, 1.0 = perfect.
  LASSO (L1)    Penalty that pushes most coefficients to exactly 0 -> selection.
  RIDGE (L2)    Penalty that shrinks coefficients but keeps correlated genes.
  ELASTIC NET   Mix of both. l1_ratio = 0.5 means half Lasso, half Ridge.
  ALPHA         How strong the penalty is. Bigger alpha -> fewer genes kept.
  HALLMARK      One of 50 curated MSigDB gene sets, each a well-known
                biological process (hypoxia, DNA repair, ...).
  ADJACENCY     Gene x gene matrix saying which genes are connected (1) or
                not (0). The "roads" of the city map.
  PRIOR         Extra edge weights multiplied onto REGEN's kNN roads:
                none (all 1), |Pearson| or |Spearman| correlation.
  kNN GRAPH     Connect each gene to its k most similar genes. REGEN rebuilds
                it in every forward pass from the learned gene embeddings.
  WF1 / BalAcc  Weighted F1 and Balanced Accuracy: metrics that stay honest
                when one class (living) is much bigger than the other.
