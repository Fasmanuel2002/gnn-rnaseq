import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "dataset"))
from preprocessing import Preprocess


def test_gene_filters_and_log2():
    pp = Preprocess(cga_dataset="", mrna_dataset="")
    df = pd.DataFrame({
        "OK": [100.0] * 100,
        "ONE_ZERO": [0.0] + [100.0] * 99,   # 1% zeros -> kept
        "TWO_ZEROS": [0.0] * 2 + [100.0] * 98,  # 2% zeros -> dropped
        "LOW": [10.0] * 100,                  # median 10 < 50 -> dropped
    })
    out = pp.eliminate_low_median_genes(pp.eliminate_zero_genes(df))
    assert list(out.columns) == ["OK", "ONE_ZERO"]
    assert np.log2(out + 1)["OK"].iloc[0] == np.log2(101)


def test_hallmark_filter_keeps_order():
    from hallmarks import hallmark_filter
    sets = {"H1": {"A", "B"}, "H2": {"B", "C"}}
    assert hallmark_filter(sets, ["C", "D", "A"]) == ["C", "A"]  # D is in no Hallmark


def test_correlation_prior():
    from graph_init import correlation_prior
    X = pd.DataFrame({"A": [1.0, 2, 3, 4], "B": [4.0, 3, 2, 1], "C": [5.0, 5, 5, 5]})
    prior = correlation_prior(X, "pearson")
    assert prior.loc["A", "B"] == 1.0           # perfect negative correlation -> |corr| = 1
    assert prior.loc["A", "C"] == 0.0           # constant gene -> NaN -> 0
    assert (correlation_prior(X, "none").to_numpy() == 1).all()


def test_cox_selection_finds_prognostic_gene():
    from gene_selection import elastic_net_cox_genes
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 6)), columns=[f"G{i}" for i in range(6)])
    time = pd.Series(np.exp(-1.5 * X["G0"] + rng.normal(scale=0.3, size=150)))  # high G0 -> dies early
    event = pd.Series(rng.random(150) < 0.7)
    assert "G0" in elastic_net_cox_genes(X, event=event, time=time)
