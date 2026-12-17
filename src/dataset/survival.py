import pandas as pd


def censor_at_months(df : pd.DataFrame, months : int | None) -> pd.DataFrame:
    """
    Censoring the months from my previous repository : https://github.com/Fasmanuel2002/UPSA_Thesis_Research/blob/master/src/utils/kapplan_meir.py
    Make so when its censoring, it has the months on it
    """
    if months is None:
        print(f"Survival: full follow-up | alive {(df['label'] == 0).sum()} / deceased {df['label'].sum()}")
        return df

    df = df.copy()
    time = df["Overall Survival (Months)"]

    print(f"Survival before {months} months censoring: alive {(df['label'] == 0).sum()} / deceased {df['label'].sum()}")

    df["label"] = ((df["label"] == 1) & (time <= months)).astype(int) #Died after the cutoff -> alive at the cutoff

    df["Overall Survival (Months)"] = time.clip(upper=months)

    print(f"Survival after {months} months censoring: alive {(df['label'] == 0).sum()} / deceased {df['label'].sum()}")

    #Alive with follow-up < months: their status at the cutoff is unknown, but they count as 0
    n_unknown = ((df["label"] == 0) & (time < months)).sum()
    print(f"Alive with follow-up < {months} months (status at {months} months unknown, counted as alive): {n_unknown}")
    return df
