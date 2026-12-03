import pandas as pd


def correlation_prior(X_train : pd.DataFrame, method : str = "pearson") -> pd.DataFrame:
    """
    Edge weights gene x gene for REGEN, only with the train patients
    none -> all 1 (paper "None"), pearson -> |Pearson|, spearman -> |Spearman|
    """
    if method == "none":
        return pd.DataFrame(1.0, index=X_train.columns, columns=X_train.columns)

    prior = X_train.corr(method=method).abs() #-0.9 is as strong as +0.9, and negative weights break the GCN normalization
    prior = prior.fillna(0.0) #Constant gene -> NaN correlation -> 0
    print(f"{method} prior: {prior.shape[0]} x {prior.shape[1]} genes, mean |corr| {prior.to_numpy().mean():.3f}")
    return prior
