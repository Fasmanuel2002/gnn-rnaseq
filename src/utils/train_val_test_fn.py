import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from src.model.REGEN import REGEN
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from typing import Tuple

def train_function(
        regen_model : REGEN,
        train_loader : DataLoader,
        optimizer : optim.Adam,
        criterion : nn.BCEWithLogitsLoss,
        device) -> float:

    regen_model.train()
    epoch_loss = 0.0
    total_samples = 0

    for (x_genes, y_labels) in train_loader:
        x_genes, y_labels = x_genes.to(device), y_labels.to(device) # shape -> (Batch size, genes), (Batch size)
        optimizer.zero_grad(set_to_none=True) #Put all gradients into zero

        logits, _ = regen_model(x_genes) # shape -> (Batch size), no sigmoid because BCEWithLogitsLoss does it

        loss = criterion(logits, y_labels)

        batch_samples = y_labels.size(0)

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item() * batch_samples

        total_samples += batch_samples

    return epoch_loss / total_samples


def validation_function(
        regen_model : REGEN,
        validation_loader : DataLoader,
        criterion : nn.BCEWithLogitsLoss,
        device) -> Tuple[float, float]:
    """Return (val_loss, val_auroc) for early stopping on AUROC"""
    regen_model.eval()
    epoch_loss = 0.0
    total_samples = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for (x_genes, y_labels) in validation_loader:
            x_genes, y_labels = x_genes.to(device), y_labels.to(device)

            logits, _ = regen_model(x_genes)

            loss = criterion(logits, y_labels)

            probabilities = torch.sigmoid(logits)

            all_probs.extend(probabilities.cpu().numpy())
            all_labels.extend(y_labels.cpu().numpy())

            batch_samples = y_labels.size(0)

            epoch_loss += loss.item() * batch_samples
            total_samples += batch_samples

    val_loss = epoch_loss / total_samples
    val_auroc = roc_auc_score(np.asarray(all_labels).astype(int), np.asarray(all_probs))

    return val_loss, val_auroc


def test_function(
        regen_model : REGEN,
        test_loader : DataLoader,
        criterion : nn.BCEWithLogitsLoss,
        device,
        threshold : float = 0.5) -> Tuple:

    regen_model.eval()
    all_test_y_probs = []
    all_test_y_true = []
    epoch_loss = 0.0
    total_samples = 0
    with torch.inference_mode():
        for (x_genes, y_labels) in test_loader:
            x_genes, y_labels = x_genes.to(device), y_labels.to(device)
            logits, _ = regen_model(x_genes)
            loss = criterion(logits, y_labels)

            probabilities = torch.sigmoid(logits) #Probability of deceased

            all_test_y_probs.extend(probabilities.cpu().numpy())

            all_test_y_true.extend(y_labels.cpu().numpy())

            batch_samples = y_labels.size(0)

            epoch_loss += loss.item() * batch_samples
            total_samples += batch_samples

        all_test_y_probs = np.asarray(all_test_y_probs)

        all_test_y_true = np.asarray(all_test_y_true).astype(int)

        predictions = (all_test_y_probs >= threshold).astype(int) #0.5 because pos_weight already balances the classes

        test_total_loss = epoch_loss / total_samples

        test_weighted_f1 = f1_score(all_test_y_true, predictions, average="weighted") #Metric of the paper

        test_balanced_accuracy = balanced_accuracy_score(all_test_y_true, predictions) #Metric of the paper

        test_auroc = roc_auc_score(all_test_y_true, all_test_y_probs)

    return test_total_loss, test_weighted_f1, test_balanced_accuracy, test_auroc, all_test_y_probs #Probabilities in the order of the test patients (no shuffle) for the Kaplan-Meier
