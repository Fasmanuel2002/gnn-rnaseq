import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # torch has no wheel for Intel Macs: skipped there, runs on Colab / Windows
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "model"))
from REGEN import REGEN


def test_regen_forward_and_backward():
    G = 30
    prior = torch.rand(G, G).abs()
    model = REGEN(k=3, gcn_layers=2, dimensionality=8, prior=(prior + prior.T) / 2, hidden_dim=16)
    logits, A = model(torch.randn(4, G))
    assert logits.shape == (4,)
    assert A.shape == (4, G, G) and (A == A.transpose(1, 2)).all() and A.diagonal(dim1=1, dim2=2).sum() == 0
    torch.nn.BCEWithLogitsLoss()(logits, torch.tensor([0.0, 1, 0, 1])).backward()
    assert model.linear_layer.weight.grad.abs().sum() > 0  # gradients reach the embedding
