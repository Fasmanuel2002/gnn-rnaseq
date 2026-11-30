import torch.nn as nn
import torch

class REGEN(nn.Module):
    def __init__(self, gcn_layers : int, num_genes, dimensionality : int):
        super().__init__()

        self.linear_layer = nn.Linear(in_features=1, out_features=dimensionality)

    def forward(self, x : torch.Tensor):
        x = x.unsqueeze(-1) # B, G -> B,G,1
        x = self.linear_layer(x) #B, G, d
