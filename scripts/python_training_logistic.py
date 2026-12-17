import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.dataset.preprocessing import Preprocess
from src.dataset.survival import censor_at_months
from src.dataset.gene_selection import elastic_net_cox_genes
from src.dataset.hallmarks import load_hallmarks, hallmark_filter
from src.utils.kaplan_meier import k_m_surv
from src.utils.metrics import report_results


def main():
    """
    Baseline for REGEN: elastic-net logistic regression with the same folds, genes and 0.5 threshold as training.py
    """
    with open("src/config/globalconfig.yaml", "r") as file:
        config = yaml.safe_load(file)

    seed = config["project"]["seed"]
    threshold = 0.5

    #Same data and same label as training.py
    df = Preprocess(cga_dataset=config["data"]["clinical_path"], mrna_dataset=config["data"]["mrna_path"]).run_pipeline()
    df = censor_at_months(df, months=config["survival"]["months"]) #60 -> censored at 5 years, None -> full follow-up

    gene_columns = df.columns.drop(["Patient ID", "label", "Overall Survival (Months)"])
    hallmarks = load_hallmarks(config["data"]["hallmarks_path"])

    #Same folds as training.py
    outer_folds = StratifiedKFold(n_splits=config["training"]["n_folds"], shuffle=True, random_state=seed)
    results = []

    for (fold, (train_idx, test_idx)) in enumerate(outer_folds.split(df, df["label"]), start=1):
        print(f"\n========== Baseline fold {fold} ==========")
        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]

        #Same 90/10 split as REGEN, so the genes are chosen on the same patients (the 10% validation is not used here)
        df_train, _ = train_test_split(
            df_train,
            test_size=config["training"]["val_size"],
            stratify=df_train["label"],
            random_state=seed)

        #Same genes as REGEN: Hallmark filter, then elastic-net Cox on the training split
        hallmark_genes = hallmark_filter(hallmarks=hallmarks, genes=gene_columns.tolist())
        genes = elastic_net_cox_genes(
            X_train=df_train[hallmark_genes],
            event=df_train["label"],
            time=df_train["Overall Survival (Months)"],
            l1_ratio=config["gene_selection"]["l1_ratio"],
            n_alphas=config["gene_selection"]["n_alphas"],
            n_genes=config["gene_selection"]["n_genes"])

        #Z-score: the scaler is fitted on the training split only
        scaler = StandardScaler()
        X_train = scaler.fit_transform(df_train[genes].to_numpy())
        X_test = scaler.transform(df_test[genes].to_numpy())

        y_train = df_train["label"].to_numpy()
        y_test = df_test["label"].to_numpy()

        #Elastic net: l1_ratio=0.5 with the saga solver (sklearn 1.8+ deprecated penalty="elasticnet", same model)
        logistic_model = LogisticRegression(
            l1_ratio=0.5,
            solver="saga",
            class_weight="balanced", #Same role as pos_weight in REGEN
            max_iter=5000, #saga needs more than the default 100 iterations to converge
            random_state=seed)

        logistic_model.fit(X_train, y_train)

        n_nonzero = int((logistic_model.coef_ != 0).sum())
        print(f"Logistic regression: {len(genes)} genes -> {n_nonzero} nonzero coefficients")

        #Probability of deceased, then the fixed 0.5 threshold
        test_probabilities = logistic_model.predict_proba(X_test)[:, 1]
        predictions = (test_probabilities >= threshold).astype(int)

        #Same metrics as test_function of REGEN
        test_weighted_f1 = f1_score(y_test, predictions, average="weighted")
        test_balanced_accuracy = balanced_accuracy_score(y_test, predictions)
        test_auroc = roc_auc_score(y_test, test_probabilities)
        print(f"baseline fold {fold} | test WF1 {test_weighted_f1:.4f} | test BalAcc {test_balanced_accuracy:.4f} | test AUROC {test_auroc:.4f}")

        #Kaplan-Meier: High vs Low risk at the median predicted probability
        km_chi2, km_p_value = k_m_surv(
            risk=test_probabilities,
            time=df_test["Overall Survival (Months)"].to_numpy(),
            event=y_test,
            model_name="baseline_logreg",
            fold=fold,
            results_dir=config["data"]["results_dir"])

        results.append({
            "fold": fold,
            "n_hallmark_genes": len(hallmark_genes),
            "n_genes": len(genes),
            "n_nonzero_coefficients": n_nonzero,
            "test_weighted_f1": test_weighted_f1,
            "test_balanced_accuracy": test_balanced_accuracy,
            "test_auroc": test_auroc,
            "km_logrank_chi2": km_chi2,
            "km_logrank_p": km_p_value,
            "genes": genes})

    report_results(results, config, results_name="results_baseline_logreg.json")


if __name__ == "__main__":
    main()
