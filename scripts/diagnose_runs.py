import os
import sys
import glob
import datetime
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.dataset.preprocessing import Preprocess
from src.dataset.survival import censor_at_months


def print_runs(runs_dir : str):
    """
    Prints one summary per TensorBoard event file of every fold folder (reads the files, no TensorBoard server)
    More than one event file in a fold folder = several runs drawn on top of each other in TensorBoard
    """
    for fold_dir in sorted(glob.glob(os.path.join(runs_dir, "fold_*"))):
        event_files = sorted(glob.glob(os.path.join(fold_dir, "events.out.tfevents.*")))
        print(f"\n{os.path.basename(fold_dir)}: {len(event_files)} event files")

        for event_file in event_files:
            accumulator = EventAccumulator(event_file)
            accumulator.Reload() #Reads the file from disk

            #One array of values per tag: "Loss/train", "Loss/val", "AUROC/val", "Test/..."
            scalars = {}
            for tag in accumulator.Tags()["scalars"]:
                scalars[tag] = np.array([event.value for event in accumulator.Scalars(tag)])

            #The file name has the start time: events.out.tfevents.<seconds>.<machine>...
            start_seconds = int(os.path.basename(event_file).split(".")[3])
            start = datetime.datetime.fromtimestamp(start_seconds)
            print(f"  {os.path.basename(event_file)} (started {start:%H:%M:%S})")

            if not scalars:
                print("    empty: the run crashed before the first epoch")
                continue

            train_loss = scalars["Loss/train"]
            val_loss = scalars["Loss/val"]
            val_auroc = scalars["AUROC/val"]
            print(f"    epochs {len(train_loss)} | train loss {train_loss[0]:.3f} -> {train_loss[-1]:.3f} | val loss {val_loss[0]:.3f} -> {val_loss[-1]:.3f}")

            #Noise inside one run = mean jump of the val AUROC from one epoch to the next
            mean_jump = np.abs(np.diff(val_auroc)).mean()
            print(f"    val AUROC best {val_auroc.max():.3f} at epoch {val_auroc.argmax() + 1} | mean epoch-to-epoch jump {mean_jump:.4f}")

            if "Test/auroc" in scalars:
                print(f"    test AUROC {scalars['Test/auroc'][0]:.3f}")
            else:
                print("    no test scalars: the run was stopped before the test")


def print_fold_counts(df : pd.DataFrame, seed : int, n_folds : int, val_size : float):
    """
    Deceased / alive in every train, validation and test split, with the same splits as training.py
    """
    outer_folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for (fold, (train_idx, test_idx)) in enumerate(outer_folds.split(df, df["label"]), start=1):
        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]

        #Same 90/10 split as training.py
        df_train, df_val = train_test_split(
            df_train,
            test_size=val_size,
            stratify=df_train["label"],
            random_state=seed)

        for (split_name, split_df) in [("train", df_train), ("val", df_val), ("test", df_test)]:
            n_deceased = split_df["label"].sum()
            n_alive = (split_df["label"] == 0).sum()
            print(f"  fold {fold} {split_name:5}: deceased {n_deceased:3} | alive {n_alive:3} | {n_deceased / len(split_df):.1%} deceased")

        #AUROC = fraction of (deceased, alive) pairs ranked right, so one deceased patient can move it by up to 1 / n_deceased
        n_deceased_val = df_val["label"].sum()
        print(f"  fold {fold} val: one deceased patient can move the AUROC by up to {1 / n_deceased_val:.3f}")


def main():
    runs_dir = sys.argv[1] #For example runs/20261217-130351_pearson

    with open("src/config/globalconfig.yaml", "r") as file:
        config = yaml.safe_load(file)

    print("========== TensorBoard event files ==========")
    print_runs(runs_dir)

    df = Preprocess(cga_dataset=config["data"]["clinical_path"], mrna_dataset=config["data"]["mrna_path"]).run_pipeline()

    #Full follow-up and 60 months give different labels, so different folds
    for months in [None, 60]:
        print(f"\n========== Fold counts, survival months = {months} ==========")
        print_fold_counts(
            df=censor_at_months(df, months),
            seed=config["project"]["seed"],
            n_folds=config["training"]["n_folds"],
            val_size=config["training"]["val_size"])


if __name__ == "__main__":
    main()
