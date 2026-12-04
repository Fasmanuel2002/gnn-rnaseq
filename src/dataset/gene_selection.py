import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv


def _eval_inner_fold(
        train_idx : np.ndarray,
        val_idx : np.ndarray,
        X : np.ndarray,
        y_surv : Surv,
        alphas : np.ndarray,
        l1_ratio : float) -> np.ndarray:
    #Inner fold CV: fit CoxNet on train, eval C-index on validation for each alpha
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[train_idx])
    X_va = scaler.transform(X[val_idx])
    y_tr, y_va = y_surv[train_idx], y_surv[val_idx]

    model = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=alphas)
    model.fit(X_tr, y_tr)

    risk_scores = X_va @ model.coef_
    scores = np.full(len(alphas), 0.5)

    for i in range(model.coef_.shape[1]):
        if np.all(model.coef_[:, i] == 0):
            scores[i] = 0.5
        else:
            try:
                scores[i] = concordance_index_censored(
                    y_va["event"],
                    y_va["time"],
                    risk_scores[:, i]
                )[0]
            except Exception:
                scores[i] = 0.5

    return scores


def elastic_net_cox_genes(
        X_train : pd.DataFrame,
        event : pd.Series,
        time : pd.Series,
        l1_ratio : float = 0.5,
        n_alphas : int = 100,
        n_genes : int = 300) -> list[str]:
    """
    Elastic net Cox fitted only with the train patients, returns n_genes genes (fewer only if the whole path has fewer)
    """
    assert "Overall Survival (Months)" not in X_train.columns, "survival time in X (leakage)"

    y_surv = Surv.from_arrays(event=event.astype(bool), time=time)
    X_np = X_train.to_numpy(dtype=np.float64)

    #1. Alpha path on full training set
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_np)
    path = CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, n_alphas=n_alphas)
    path.fit(X_scaled, y_surv)
    alphas = path.alphas_

    #2. Inner 5-fold CV to choose best alpha
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    fold_scores = Parallel(n_jobs=-1)(
        delayed(_eval_inner_fold)(tr_idx, va_idx, X_np, y_surv, alphas, l1_ratio)
        for tr_idx, va_idx in kf.split(X_np)
    )

    mean_scores = np.mean(fold_scores, axis=0)
    best_idx = int(np.argmax(mean_scores))
    best_score = float(mean_scores[best_idx])

    #3. Rank: genes of the best alpha by |coef|, then the rest by how early they enter the path (bigger alpha = stronger gene)
    best_abs_coef = np.abs(path.coef_[:, best_idx])
    in_path = path.coef_ != 0 # shape -> (genes, alphas), alphas go from big to small
    entry = np.where(in_path.any(axis=1), in_path.argmax(axis=1), len(alphas)) #len(alphas) = never enters

    order = np.lexsort((entry, -best_abs_coef)) #The last key is the main one
    order = order[entry[order] < len(alphas)][:n_genes] #Never take a gene that is 0 in the whole path

    n_nonzero = int((best_abs_coef > 0).sum())
    genes = X_train.columns[order].tolist()
    print(f"Elastic net Cox (inner C-index {best_score:.3f}): {X_train.shape[1]} -> {n_nonzero} nonzero at best alpha -> kept {len(genes)} (filled from the path: {max(len(genes) - n_nonzero, 0)})")
    return genes
