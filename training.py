import random
import numpy as np
import torch
import torch.nn as nn

from src.dataset.preprocessing import Preprocess
from src.dataset.survival import censor_at_months
from src.dataset.gene_selection import elastic_net_cox_genes
from src.dataset.hallmarks import load_hallmarks, hallmark_filter
from src.dataset.graph_init import correlation_prior
from src.dataset.dataset import GeneExpressionDataset
from src.dataset.dataloaders import create_dataloaders
from src.model.REGEN import REGEN
from src.utils.train_val_test_fn import train_function, validation_function, test_function
from src.utils.early_stopping import EarlyStopping
from src.utils.metrics import report_results
from src.utils.kaplan_meier import k_m_surv
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.tensorboard import SummaryWriter
import os
from datetime import datetime

def main():
    with open("src/config/globalconfig.yaml", "r") as file:
        config = yaml.safe_load(file)

    seed = config["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("GPU is available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Model of GPU:", torch.cuda.get_device_name(0))

    #Preprocess: Patient ID | label | Overall Survival (Months) | genes
    df = Preprocess(cga_dataset=config["data"]["clinical_path"], mrna_dataset=config["data"]["mrna_path"]).run_pipeline()
    df = censor_at_months(df, months=config["survival"]["months"]) #60 -> label and time censored at 5 years, None -> full follow-up
    gene_columns = df.columns.drop(["Patient ID", "label", "Overall Survival (Months)"]) #The survival time is the target of Cox, never a feature
    hallmarks = load_hallmarks(config["data"]["hallmarks_path"])

    outer_folds = StratifiedKFold(n_splits=config["training"]["n_folds"], shuffle=True, random_state=seed)
    results = []
    logs_dir = config["data"].get("tensorboard_logs_dir", "runs")
    os.makedirs(logs_dir, exist_ok=True)
    run_time = datetime.now().strftime("%Y%m%d-%H%M%S") #Each run gets its own folder, so TensorBoard doesn't draw runs on top of each other

    for (fold, (train_idx, test_idx)) in enumerate(outer_folds.split(df, df["label"]), start=1):
        print(f"Fold {fold}")
        prior_name = config["model"]["prior"]
        writer = SummaryWriter(log_dir=os.path.join(logs_dir, f"{run_time}_{prior_name}", f"fold_{fold}"))
        df_train, df_test = df.iloc[train_idx], df.iloc[test_idx]

        #10% of the train for validation, the test is not touched until the end
        df_train, df_val = train_test_split(df_train, test_size=config["training"]["val_size"], stratify=df_train["label"], random_state=seed)

        #Hallmark filter FIRST, then elastic net Cox on hallmark genes only
        hallmark_genes = hallmark_filter(hallmarks=hallmarks, genes=gene_columns.tolist())
        cox_genes = elastic_net_cox_genes(
            X_train=df_train[hallmark_genes],
            event=df_train["label"],
            time=df_train["Overall Survival (Months)"],
            l1_ratio=config["gene_selection"]["l1_ratio"],
            n_alphas=config["gene_selection"]["n_alphas"],
            n_genes=config["gene_selection"]["n_genes"])
        genes = cox_genes

        #Adjust k if too many genes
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

        #Create dataloaders
        train_loader, val_loader, test_loader = create_dataloaders(train_dataset, val_dataset, test_dataset, num_workers=config["training"]["num_workers"], batch_size=config["training"]["batch_size"], seed=seed)

        #Initialize the model
        regen_model = REGEN(
            k=k,
            gcn_layers=config["model"]["gcn_layers"],
            dimensionality=config["model"]["dimensionality"],
            prior=prior,
            hidden_dim=config["model"]["hidden_dim"],
            n_genes=len(genes),
            dropout=config["model"]["dropout"]).to(device=device)

        num_parameters = sum(parameter.numel() for parameter in regen_model.parameters() if parameter.requires_grad)
        print(f"Model: {len(genes)} genes, k={k}, {num_parameters:,} parameters")

        #Weighted loss: pos_weight = n_alive / n_deceased
        n_deceased = df_train["label"].sum()
        n_alive = len(df_train) - n_deceased
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_alive / n_deceased, dtype=torch.float32, device=device))

        epochs = config["training"]["epochs"]
        weight_decay = config["training"].get("weight_decay", 1e-4)
        optimizer = torch.optim.Adam(regen_model.parameters(), lr=config["training"]["learning_rate"], weight_decay=weight_decay)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        early_stopping = EarlyStopping(patience=config["training"]["patience"], mode="max", verbose=False, path=f"Best_CheckPoint_model_fold{fold}.pt")

        for epoch in range(1, epochs + 1):
            train_loss = train_function(regen_model, train_loader, optimizer, criterion, device)
            val_loss, val_auroc = validation_function(regen_model, val_loader, criterion, device)

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("AUROC/val", val_auroc, epoch)

            lr_scheduler.step()

            print(f"fold {fold} | epoch {epoch} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | val AUROC {val_auroc:.4f}")

            early_stopping(val_auroc, regen_model)
            if early_stopping.early_stop:
                print("Early stopping triggered")
                break

        #Test only once, with best validation AUROC weights
        early_stopping.load_best_weights(regen_model)
        test_loss, test_weighted_f1, test_balanced_accuracy, test_auroc, test_probabilities = test_function(regen_model, test_loader, criterion, device)
        print(f"fold {fold} | test loss {test_loss:.4f} | test WF1 {test_weighted_f1:.4f} | test BalAcc {test_balanced_accuracy:.4f} | test AUROC {test_auroc:.4f}")

        writer.add_scalar("Test/loss", test_loss, fold)
        writer.add_scalar("Test/weighted_f1", test_weighted_f1, fold)
        writer.add_scalar("Test/balanced_accuracy", test_balanced_accuracy, fold)
        writer.add_scalar("Test/auroc", test_auroc, fold)
        writer.close()

        km_chi2, km_p_value = k_m_surv(
            risk=test_probabilities,
            time=df_test["Overall Survival (Months)"].to_numpy(),
            event=df_test["label"].to_numpy(),
            model_name=f"REGEN_{prior_name}",
            fold=fold,
            results_dir=config["data"]["results_dir"])

        results.append({
            "fold": fold,
            "n_hallmark_genes": len(hallmark_genes),
            "n_cox_genes": len(cox_genes),
            "n_genes": len(genes),
            "test_weighted_f1": test_weighted_f1,
            "test_balanced_accuracy": test_balanced_accuracy,
            "test_auroc": test_auroc,
            "km_logrank_chi2": km_chi2,
            "km_logrank_p": km_p_value,
            "genes": genes})

    report_results(results, config)

if __name__ == "__main__":
    main()
