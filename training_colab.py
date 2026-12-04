
import os
import copy
import random
import yaml
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.tensorboard import SummaryWriter

from src.dataset.preprocessing import Preprocess
from src.dataset.gene_selection import elastic_net_cox_genes
from src.dataset.hallmarks import load_hallmarks, hallmark_filter
from src.dataset.graph_init import correlation_prior
from src.dataset.dataset import GeneExpressionDataset
from src.dataset.dataloaders import create_dataloaders
from src.model.REGEN import REGEN
from src.utils.train_val_test_fn import train_function, validation_function, test_function
from src.utils.early_stopping import EarlyStopping
from src.utils.metrics import report_results


def get_base_dir():
    """Returns the Google Drive project path in Colab, or current directory locally."""
    colab_drive_dir = "/content/drive/MyDrive/GNN-rna-seq"
    if os.path.exists(colab_drive_dir):
        return colab_drive_dir
    return "."


def resolve_path(base_dir, path):
    """Joins relative paths from config with base_dir; leaves absolute paths unchanged."""
    return path if os.path.isabs(path) else os.path.join(base_dir, path)


def main():
    base_dir = get_base_dir()
    print(f"Using base directory: {base_dir}")

    with open("src/config/globalconfig.yaml", "r") as file:
        config = yaml.safe_load(file)

    seed = config["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("GPU is available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Model of GPU:", torch.cuda.get_device_name(0))

    #Resolve data paths against Google Drive directory
    clinical_path = resolve_path(base_dir, config["data"]["clinical_path"])
    mrna_path = resolve_path(base_dir, config["data"]["mrna_path"])
    hallmarks_path = resolve_path(base_dir, config["data"]["hallmarks_path"])

    #Preprocess: Patient ID | label | Overall Survival (Months) | genes
    df = Preprocess(cga_dataset=clinical_path, mrna_dataset=mrna_path).run_pipeline()
    gene_columns = df.columns.drop(["Patient ID", "label", "Overall Survival (Months)"])
    hallmarks = load_hallmarks(hallmarks_path)

    outer_folds = StratifiedKFold(n_splits=config["training"]["n_folds"], shuffle=True, random_state=seed)
    results = []

    #Save logs and checkpoints directly to Google Drive
    logs_dir = resolve_path(base_dir, config["data"].get("tensorboard_logs_dir", "runs"))
    checkpoints_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(checkpoints_dir, exist_ok=True)

    for (fold, (train_idx, test_idx)) in enumerate(outer_folds.split(df, df["label"]), start=1):
        print(f"\n========== Fold {fold} ==========")
        prior_name = config["model"]["prior"]
        writer = SummaryWriter(log_dir=os.path.join(logs_dir, f"fold_{fold}_{prior_name}"))
        df_train, df_test = df.iloc[train_idx], df.iloc[test_idx]

        #10% of the train for validation, the test is not touched until the end
        df_train, df_val = train_test_split(
            df_train,
            test_size=config["training"]["val_size"],
            stratify=df_train["label"],
            random_state=seed
        )

        #Hallmark filter FIRST, then elastic net Cox on hallmark genes only
        hallmark_genes = hallmark_filter(hallmarks=hallmarks, genes=gene_columns.tolist())
        cox_genes = elastic_net_cox_genes(
            X_train=df_train[hallmark_genes],
            event=df_train["label"],
            time=df_train["Overall Survival (Months)"],
            l1_ratio=config["gene_selection"]["l1_ratio"],
            n_alphas=config["gene_selection"]["n_alphas"],
            n_genes=config["gene_selection"]["n_genes"]
        )
        genes = cox_genes

        #The kNN needs at least k other genes
        k = min(config["model"]["k"], len(genes) - 1)
        if k < config["model"]["k"]:
            print(f"Adjusted k: {config['model']['k']} -> {k} (n_genes={len(genes)})")

        #Prior of the edges (none, pearson, spearman) only with the train
        prior = correlation_prior(X_train=df_train[genes], method=config["model"]["prior"])
        prior = torch.tensor(prior.to_numpy(), dtype=torch.float32)

        #Initialize datasets with z-scoring: train fits scaler, val/test use train scaler
        train_dataset = GeneExpressionDataset(df_train, genes, scaler=None, is_train=True)
        val_dataset = GeneExpressionDataset(df_val, genes, scaler=train_dataset.scaler, is_train=False)
        test_dataset = GeneExpressionDataset(df_test, genes, scaler=train_dataset.scaler, is_train=False)

        print(f"Gene selection: {len(hallmark_genes)} hallmark -> {len(cox_genes)} selected | Z-scored on train fold")

        #Create dataloaders (cap num_workers at 2 on Colab to avoid warnings)
        num_workers = min(config["training"]["num_workers"], 2)
        train_loader, val_loader, test_loader = create_dataloaders(
            train_dataset,
            val_dataset,
            test_dataset,
            num_workers=num_workers,
            batch_size=config["training"]["batch_size"],
            seed=seed
        )

        #Initialize the model
        regen_model = REGEN(
            k=k,
            gcn_layers=config["model"]["gcn_layers"],
            dimensionality=config["model"]["dimensionality"],
            prior=prior,
            hidden_dim=config["model"]["hidden_dim"],
            n_genes=len(genes), #NEW: the flatten readout has one weight block per gene
            dropout=config["model"]["dropout"]
        ).to(device=device)

        num_parameters = sum(p.numel() for p in regen_model.parameters() if p.requires_grad)
        print(f"Model: {len(genes)} genes, k={k}, {num_parameters:,} parameters")

        #Pos weight for class imbalance
        n_deceased = df_train["label"].sum()
        n_alive = len(df_train) - n_deceased
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(n_alive / n_deceased, dtype=torch.float32, device=device)
        )

        epochs = config["training"]["epochs"]
        weight_decay = config["training"].get("weight_decay", 1e-4)
        optimizer = torch.optim.Adam(
            regen_model.parameters(),
            lr=config["training"]["learning_rate"],
            weight_decay=weight_decay
        )
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        #NEW: sanity check on a COPY, so the real model starts training from its fresh weights
        if fold == 1:
            sanity_model = copy.deepcopy(regen_model).eval() #eval = no dropout, so it can memorise
            sanity_optimizer = torch.optim.Adam(sanity_model.parameters(), lr=0.01)
            batch_x, batch_y = next(iter(train_loader))
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            for _ in range(200):
                sanity_optimizer.zero_grad()
                batch_loss = criterion(sanity_model(batch_x)[0], batch_y)
                batch_loss.backward()
                sanity_optimizer.step()
            print(f"Sanity check: loss on one batch of {len(batch_y)} after 200 steps = {batch_loss.item():.4f} (should be close to 0)")

        checkpoint_path = os.path.join(checkpoints_dir, f"Best_CheckPoint_model_fold{fold}_{prior_name}.pt")
        early_stopping = EarlyStopping(
            patience=config["training"]["patience"],
            mode="max", #NEW: keep the weights of the best validation AUROC
            verbose=False,
            path=checkpoint_path
        )

        for epoch in range(1, epochs + 1):
            train_loss = train_function(regen_model, train_loader, optimizer, criterion, device)
            val_loss, val_auroc = validation_function(regen_model, val_loader, criterion, device)

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("AUROC/val", val_auroc, epoch)
            lr_scheduler.step()

            print(f"fold {fold} | epoch {epoch} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | val AUROC {val_auroc:.4f}")

            early_stopping(val_auroc, regen_model) #NEW: AUROC instead of loss
            if early_stopping.early_stop:
                print("Early stopping triggered")
                break

        #Test only once, with best validation AUROC weights
        early_stopping.load_best_weights(regen_model)
        test_loss, test_weighted_f1, test_balanced_accuracy, test_auroc = test_function(
            regen_model,
            test_loader,
            criterion,
            device
        )
        print(
            f"fold {fold} | test loss {test_loss:.4f} | test WF1 {test_weighted_f1:.4f} | "
            f"test BalAcc {test_balanced_accuracy:.4f} | test AUROC {test_auroc:.4f}"
        )

        writer.add_scalar("Test/loss", test_loss, fold)
        writer.add_scalar("Test/weighted_f1", test_weighted_f1, fold)
        writer.add_scalar("Test/balanced_accuracy", test_balanced_accuracy, fold)
        writer.add_scalar("Test/auroc", test_auroc, fold)
        writer.close()

        results.append({
            "fold": fold,
            "n_hallmark_genes": len(hallmark_genes),
            "n_cox_genes": len(cox_genes),
            "n_genes": len(genes),
            "test_weighted_f1": test_weighted_f1,
            "test_balanced_accuracy": test_balanced_accuracy,
            "test_auroc": test_auroc,
            "genes": genes
        })

    report_results(results, config)
  

if __name__ == "__main__":
    main()
