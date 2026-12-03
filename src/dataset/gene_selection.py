import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv


def elastic_net_cox_genes(
        X_train : pd.DataFrame,
        event : pd.Series,
        time : pd.Series,
        l1_ratio : float = 0.5,
        n_alphas : int = 50) -> list[str]:
    """
    Elastic net Cox fitted only with the train patients, returns the genes with coefficient != 0
    """
    assert "Overall Survival (Months)" not in X_train.columns, "The survival time is in X (leakage)"
    y_surv = Surv.from_arrays(event=event.astype(bool), time=time)

    #1. Path of alphas (strength of the penalty) only with the train
    path = make_pipeline(StandardScaler(), CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, n_alphas=n_alphas))
    path.fit(X_train, y_surv)
    alphas = path[-1].alphas_

    #2. Choose the alpha with inner CV, the .score() of Cox is the C-index
    search = GridSearchCV(
        make_pipeline(StandardScaler(), CoxnetSurvivalAnalysis(l1_ratio=l1_ratio)),
        {"coxnetsurvivalanalysis__alphas": [[alpha] for alpha in alphas]},
        cv=KFold(5, shuffle=True, random_state=0),
        error_score=0.5, #If one alpha doesnt converge it counts as random (as in the sksurv docs)
        n_jobs=-1)
    search.fit(X_train, y_surv)

    #3. Selected genes = coefficients that are not 0
    coef = search.best_estimator_[-1].coef_.ravel()
    genes = list(X_train.columns[coef != 0])
    print(f"Elastic net Cox (inner C-index {search.best_score_:.3f}): {X_train.shape[1]} -> {len(genes)} genes")
    return genes
