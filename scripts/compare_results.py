import json
import pandas as pd
from pathlib import Path


def load_results(results_path : Path) -> pd.DataFrame:
    """
    Reads one results json (one row per fold) without the genes column
    """
    with open(results_path, "r") as file:
        results = json.load(file)

    results_table = pd.DataFrame(results["folds"])

    results_table = results_table.drop(columns="genes")

    return results_table


def mean_std(values : pd.Series) -> str:
    """
    Mean ± std, the same std as report_results (pandas, ddof=1)
    """
    return f"{values.mean():.3f} ± {values.std():.3f}"


def comparison_table(results_dir : Path) -> pd.DataFrame:
    """
    One row per model: Logistic Regression, REGEN Pearson, REGEN Spearman
    """
    models = {
        "Logistic Regression (elastic net)": "results_baseline_logreg.json",
        "REGEN Pearson": "results_prior_pearson.json",
        "REGEN Spearman": "results_prior_spearman.json"}

    rows = []

    for (model_name, file_name) in models.items():
        results_table = load_results(results_dir / file_name)

        #Number of folds where the Kaplan-Meier High/Low split is significant
        n_significant_folds = (results_table["km_logrank_p"] < 0.05).sum()

        rows.append({
            "Model": model_name,
            "Weighted F1": mean_std(results_table["test_weighted_f1"]),
            "Balanced accuracy": mean_std(results_table["test_balanced_accuracy"]),
            "AUROC": mean_std(results_table["test_auroc"]),
            "KM folds p < 0.05": f"{n_significant_folds} / {len(results_table)}"})

    return pd.DataFrame(rows)


def to_markdown_table(table : pd.DataFrame) -> str:
    """
    Writes the table as a markdown table: header | --- | one line per row
    """
    header = "| " + " | ".join(table.columns) + " |"

    separator = "|" + "---|" * len(table.columns)

    lines = [header, separator]

    for row in table.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")

    return "\n".join(lines)


def main():
    tables = {
        "All months (full follow-up)": Path("results/months_all"),
        "60 months (5-year endpoint)": Path("results/months_60")}

    markdown_text = ""

    for (table_name, results_dir) in tables.items():
        table = comparison_table(results_dir)

        print(f"\n========== {table_name} ==========")
        print(table.to_string(index=False))

        markdown_text += f"### {table_name}\n\n{to_markdown_table(table)}\n\n"

    output_path = Path("reports/2026-12-17/comparison_tables.md")
    output_path.write_text(markdown_text, encoding="utf-8")
    print(f"\nTables saved in {output_path}")


if __name__ == "__main__":
    main()
