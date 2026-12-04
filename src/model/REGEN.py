from typing import Tuple
from torch_geometric.nn import DenseGCNConv
import torch.nn as nn
import torch

class REGEN(nn.Module):
    def __init__(self, k: int, gcn_layers : int, dimensionality : int, prior : torch.Tensor, hidden_dim : int, n_genes : int, dropout : float = 0.2):
        super().__init__()
        self.k = k
        self.linear_layer = nn.Linear(in_features=1, out_features=dimensionality)
        self.ReLU = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.register_buffer("prior", prior)
        self.prior : torch.Tensor
        self.list_gcn = nn.ModuleList([DenseGCNConv(dimensionality, hidden_dim)] + [DenseGCNConv(hidden_dim, hidden_dim) for _ in range(gcn_layers - 1)])
        self.out = nn.Linear(n_genes * hidden_dim, out_features=1) #Flatten readout: one weight block per gene, so the model knows which gene is which

    def forward(self, x : torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x.unsqueeze(-1) # B, G -> B,G,1
        x = self.linear_layer(x) #B, G, d
        x = self.ReLU(x)
        x = self.dropout(x)

        adjency_matrix = self.build_graph(x=x)

        for gcn in self.list_gcn:
            x = self.dropout(self.ReLU(gcn(x, adjency_matrix))) # B, G, hidden_dim

        x = x.flatten(start_dim=1) # B, G * hidden_dim (a mean over genes made every patient look the same after z-scoring)
        x = self.out(x).squeeze(-1) # B, 

        return x, adjency_matrix

    def build_graph(self, x : torch.Tensor) -> torch.Tensor:
        """
        Creates the Adjency matrix: 1 where two genes are kNN neighbours, then multiplied by the prior (so weighted, not only 0/1)
        """
        with torch.no_grad():
            D = torch.cdist(x,x, p=2) #Computes the batched p-norm distance between each pair
            D.diagonal(dim1=1, dim2=2).fill_(float("inf")) # how far gene i is from gene j, inf to tell that it works in everyscale #Those diagonal entries happen to be 0, because a gene's distance to itself is always 0. So in practice "fill the diagonal with inf" turns those zeros into inf
            idx = D.topk(self.k, dim=-1, largest=False).indices #for each gene, the k genes with the smallest distance, i.e. its k most similar genes. Small distance = similar embedding = neighbour.
            A = torch.zeros_like(D).scatter_(2, idx, 1) # 1 where j is one of i's k nearest genes
            adjency_matrix = torch.maximum(A, A.transpose(2, 1)) #Computes the element-wise maximum of input and other.
            adjency_matrix = adjency_matrix * self.prior #(B,G,G) * (G,G) -> (B,G,G), prior broadcast over batch
        return adjency_matrix


