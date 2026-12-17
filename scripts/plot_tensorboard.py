import os
import sys
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def read_scalars(fold_dir : str) -> dict:
    """
    Reads the scalars of one fold folder: {"Loss/train": (epochs, values), ...}
    """
    accumulator = EventAccumulator(fold_dir)

    accumulator.Reload() #Reads the event files from disk, no TensorBoard server

    scalars = {}

    for tag in accumulator.Tags()["scalars"]:
        epochs = [event.step for event in accumulator.Scalars(tag)]
        values = [event.value for event in accumulator.Scalars(tag)]
        scalars[tag] = (epochs, values)

    return scalars


def smooth(values : list, weight : float = 0.6) -> list:
    """
    Exponential moving average, the same as the smoothing slider of TensorBoard (default 0.6)
    """
    smoothed_values = []
    last_value = values[0]

    for value in values:
        last_value = last_value * weight + (1 - weight) * value
        smoothed_values.append(last_value)

    return smoothed_values


def main():
    run_dir = sys.argv[1] #For example runs/20261217-130351_pearson
    output_path = sys.argv[2] #For example reports/2026-12-17/tb_curves_pearson_60.png

    fold_names = sorted(name for name in os.listdir(run_dir) if name.startswith("fold_"))

    plt.figure(figsize=(18, 5))

    for (plot_index, tag) in enumerate(["Loss/train", "Loss/val", "AUROC/val"], start=1):
        plt.subplot(1, 3, plot_index)

        for fold_name in fold_names:
            epochs, values = read_scalars(os.path.join(run_dir, fold_name))[tag]

            line = plt.plot(epochs, smooth(values), label=fold_name)[0]

            #Faint line = raw value, solid line = smoothed (as in TensorBoard)
            plt.plot(epochs, values, color=line.get_color(), alpha=0.25)

            #Star = epoch with the best val AUROC, the weights used on the test set
            if tag == "AUROC/val":
                best_index = values.index(max(values))
                plt.scatter(epochs[best_index], values[best_index], color=line.get_color(), marker="*", s=150, zorder=3)

        if tag == "AUROC/val":
            plt.axhline(0.5, color="grey", linestyle="--", linewidth=1) #Chance level
            plt.title("AUROC/val (* = epoch kept for test)")
        else:
            plt.title(tag)

        plt.xlabel("epoch")
        plt.grid(alpha=0.3)
        plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=110)
    print(f"Curves saved in {output_path}")


if __name__ == "__main__":
    main()
