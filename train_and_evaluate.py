import sys
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import load_dataset, URGENCY_LEVELS    # noqa: E402
from src.evaluation import Evaluator                         # noqa: E402

SHOW_PLOTS = False


def main():
    outputs = BASE_DIR / "outputs"
    outputs.mkdir(exist_ok=True)

    df = load_dataset()
    print("\nReports per emergency type:")
    print(df["type"].value_counts())
    print("\nReports per urgency level:")
    print(df["urgency"].value_counts())

    evaluator = Evaluator()

    evaluator.plot_distribution(df["type"], "Reports per emergency type",
                                outputs / "distribution_type.png")
    evaluator.plot_distribution(df["urgency"], "Reports per urgency level",
                                outputs / "distribution_urgency.png",
                                order=URGENCY_LEVELS)

    (type_summary, type_runs, yt_true, yt_pred), (urg_summary, urg_runs, yu_true, yu_pred) = (
        evaluator.run_joint(df["text"], df["type"], df["urgency"])
    )

    print("\n=== Emergency TYPE model (5 runs) ===")
    print(type_runs.round(3))
    print(type_summary.round(3).to_string(index=False))
    print("\nPer-class report (last run - type):")
    print(classification_report(yt_true, yt_pred, zero_division=0))
    evaluator.plot_confusion_matrix(yt_true, yt_pred, "Confusion matrix - emergency type",
                                    outputs / "confusion_matrix_type.png")

    print("\n=== Two-stage URGENCY (predicted type + rubric, 5 runs) ===")
    print(urg_runs.round(3))
    print(urg_summary.round(3).to_string(index=False))
    print("\nPer-class report (last run - urgency):")
    print(classification_report(yu_true, yu_pred, zero_division=0))
    evaluator.plot_confusion_matrix(yu_true, yu_pred, "Confusion matrix - urgency",
                                    outputs / "confusion_matrix_urgency.png",
                                    order=[u for u in URGENCY_LEVELS if u in set(yu_true)])

    type_summary.assign(Model="type").to_csv(outputs / "metrics_type.csv", index=False)
    urg_summary.assign(Model="urgency").to_csv(outputs / "metrics_urgency.csv", index=False)
    print("\nSaved all charts and tables in:", outputs)

    if SHOW_PLOTS:
        plt.show()


if __name__ == "__main__":
    main()
