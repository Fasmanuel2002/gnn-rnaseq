import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Any, Optional

class GeneExpressionDataset(torch.utils.data.Dataset):
    def __init__(
            self,
            df : pd.DataFrame,
            genes : list[str],
            scaler : Optional[StandardScaler] = None,
            is_train : bool = False):
        """
        Dataset with optional z-scoring. If is_train=True, fit scaler on this data.
        Otherwise, apply provided scaler (from train fold).
        """
        Y_target = df["label"]
        X_input = df[genes]

        if is_train and scaler is None:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X_input.to_numpy())
        elif scaler is not None:
            self.scaler = scaler
            X_scaled = scaler.transform(X_input.to_numpy())
        else:
            self.scaler = None
            X_scaled = X_input.to_numpy()

        self.X_genes = torch.tensor(X_scaled, dtype=torch.float32)
        self.Y_target = torch.tensor(Y_target.to_numpy(), dtype=torch.float32)

    def __getitem__(self, index : int) -> tuple:
        return self.X_genes[index], self.Y_target[index]

    def __len__(self) -> int:
        return len(self.Y_target)
