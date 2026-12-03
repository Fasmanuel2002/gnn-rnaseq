from typing import Tuple
from src.dataset.dataset import GeneExpressionDataset
from torch.utils.data import DataLoader
import torch

def create_dataloaders(
        train_dataset : GeneExpressionDataset,
        validation_dataset : GeneExpressionDataset,
        test_dataset : GeneExpressionDataset,
        num_workers : int = 0,
        batch_size : int = 16,
        seed : int = 42) -> Tuple[DataLoader, DataLoader, DataLoader]:

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator)

    validation_loader = DataLoader(
        dataset=validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers)

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers)

    return train_loader, validation_loader, test_loader
