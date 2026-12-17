import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.compare import compare_survival
from sksurv.util import Surv


def k_m_surv(
        risk : np.ndarray,
        time : np.ndarray,
        event : np.ndarray,
        model_name : str,
        fold : int,
        results_dir : str = "results") -> Tuple[float, float]:
    """
    Kaplan-Meier of the test patients split in High/Low risk at the median predicted probability, plus the log-rank test
    """
    time_points_months = [0, 12, 24, 36, 48, 60]

    time = np.asarray(time, dtype=float)

    event = np.asarray(event, dtype=bool)

    #High risk = predicted probability above the median
    group = np.where(risk > np.median(risk), "High", "Low")

    plt.figure()

    for group_name in ["High", "Low"]:
        group_time = time[group == group_name]
        group_event = event[group == group_name]

        #Number at risk = patients still followed at that month
        at_risk = [int((group_time >= month).sum()) for month in time_points_months]
        print(f"KM {model_name} fold {fold} | {group_name} risk at months {time_points_months}: {at_risk}")

        km_time, survival_probability, conf_int = kaplan_meier_estimator(group_event, group_time, conf_type="log-log")

        plt.step(km_time, survival_probability, where="post", label=f"{group_name} (n={len(group_time)}, deaths={group_event.sum()})")
        plt.fill_between(km_time, conf_int[0], conf_int[1], alpha=0.25, step="post")

    #Log-rank: are the two curves different?
    survival_target = Surv.from_arrays(event=event, time=time)
    chi2, p_value = compare_survival(survival_target, group)
    print(f"KM {model_name} fold {fold} | Log-rank: chi2={chi2:.3f}, p={p_value:.4g}")

    plt.xlabel("Months")
    plt.ylabel("Survival probability")
    plt.title(f"Kaplan-Meier of {model_name}, fold {fold}, split at the median (log-rank p={p_value:.3g})")
    plt.legend()

    Path(results_dir).mkdir(exist_ok=True)
    figure_path = Path(results_dir) / f"km_{model_name}_fold{fold}.png"

    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close() #Colab: save instead of plt.show()
    print(f"KM saved in {figure_path}")

    return float(chi2), float(p_value)
