import torch
import pandas as pd
from typing import Any

class GeneExpressionDataset(torch.utils.data.Dataset):
    def __init__(self, df : pd.DataFrame, genes : list[str]):
        Y_target = df["label"] #1 = deceased, 0 = alive
        X_input = df[genes] #Only the selected genes, in this order

        self.X_genes = torch.tensor(X_input.to_numpy(), dtype=torch.float32)

        self.Y_target = torch.tensor(Y_target.to_numpy(), dtype=torch.float32)

    def __getitem__(self, index) -> Any:
        return self.X_genes[index], self.Y_target[index]

    def __len__(self):
        return len(self.Y_target)
