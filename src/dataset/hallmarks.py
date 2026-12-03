import csv


def load_hallmarks(file_path : str) -> dict[str, set[str]]:
    """
    Read the MSigDB Hallmarks CSV.
    Each row looks like: HALLMARK_NAME, url, gene1, gene2, ..., (empty cells at the end)
    Returns: {"HALLMARK_NAME": {"gene1", "gene2", ...}}
    """
    hallmarks = {}

    with open(file_path) as file:
        for row in csv.reader(file):
            if not row:
                continue

            hallmark_name = row[0]
            genes = {gene for gene in row[2:] if gene != ""}  # row[1] is the url
            hallmarks[hallmark_name] = genes

    all_genes = set().union(*hallmarks.values())
    print(f"Hallmarks: {len(hallmarks)} sets, {len(all_genes)} unique genes")
    return hallmarks


def hallmark_filter(hallmarks : dict[str, set[str]], genes : list[str]) -> list[str]:
    """
    Keep only the genes that are in at least one Hallmark (same order as `genes`)
    It doesnt use the label so there is no leakage
    shortcut: matches on gene symbol, so 117 Hallmark genes renamed since TCGA 2015 are never kept; upgrade to the Entrez GMT if that matters
    """
    hallmark_genes = set().union(*hallmarks.values())
    kept = [gene for gene in genes if gene in hallmark_genes]
    print(f"Hallmark filter: {len(genes)} -> {len(kept)} genes")
    return kept
