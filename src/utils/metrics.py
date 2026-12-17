import json
import pandas as pd
from pathlib import Path

def report_results(results : list[dict], config : dict, results_name : str | None = None):
    """
    Prints the metrics of every fold, the mean ± std, the gene stability and saves everything in a json
    """
    results_table = pd.DataFrame(results).drop(columns="genes")
    print(results_table.to_string(index=False))

    for metric in ["test_weighted_f1", "test_balanced_accuracy", "test_auroc"]:
        print(f"{metric}: {results_table[metric].mean():.4f} ± {results_table[metric].std():.4f}")

    #Stability: how many genes are selected in all the folds
    genes_per_fold = [set(result["genes"]) for result in results]
    print(f"Genes in all the folds: {len(set.intersection(*genes_per_fold))} | Genes in at least one fold: {len(set.union(*genes_per_fold))}")

    results_dir = Path(config["data"]["results_dir"])
    results_dir.mkdir(exist_ok=True)
    results_path = results_dir / (results_name or f"results_prior_{config['model']['prior']}.json")
    results_path.write_text(json.dumps({"config": config, "folds": results}, indent=2))
    print(f"Results saved in {results_path}")
