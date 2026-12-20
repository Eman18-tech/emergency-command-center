import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split

from src.classifier import TextClassifier
from src.data_loader import assign_urgency


def _score_predictions(results, y_true, y_pred):
    results["Accuracy"].append(accuracy_score(y_true, y_pred))
    results["Precision (macro)"].append(
        precision_score(y_true, y_pred, average="macro", zero_division=0))
    results["Recall (macro)"].append(
        recall_score(y_true, y_pred, average="macro", zero_division=0))
    results["F1 (macro)"].append(
        f1_score(y_true, y_pred, average="macro", zero_division=0))
    results["F1 (weighted)"].append(
        f1_score(y_true, y_pred, average="weighted", zero_division=0))


def _summarize(results, seeds):
    summary = pd.DataFrame({
        "Metric": list(results.keys()),
        "Mean": [np.mean(v) for v in results.values()],
        "Std": [np.std(v) for v in results.values()],
    })
    runs = pd.DataFrame(results, index=["run " + str(s) for s in seeds])
    return summary, runs


class Evaluator:
    """Runs repeated train/test experiments and draws charts."""

    def __init__(self, seeds=(1, 2, 3, 4, 5), test_size=0.2):
        self.seeds = seeds
        self.test_size = test_size

    def run(self, texts, labels, name):
        """Train and test once per seed. Returns (summary, runs, y_true, y_pred)."""
        texts, labels = list(texts), list(labels)
        results = {"Accuracy": [], "Precision (macro)": [],
                   "Recall (macro)": [], "F1 (macro)": [], "F1 (weighted)": []}

        for seed in self.seeds:
            # stratify keeps the class proportions equal in the train and test parts
            x_train, x_test, y_train, y_test = train_test_split(
                texts, labels, test_size=self.test_size,
                random_state=seed, stratify=labels)

            model = TextClassifier(name)         # a fresh model for every run
            model.train(x_train, y_train)        # learn from the training part
            predicted = model.predict_many(x_test)   # guess the hidden test part
            _score_predictions(results, y_test, predicted)

        summary, runs = _summarize(results, self.seeds)
        return summary, runs, y_test, list(predicted)

    def run_joint(self, texts, type_labels, urgency_labels):
        """Evaluate type model AND two-stage urgency (predicted type + rubric) on identical splits."""
        texts = list(texts)
        type_labels = list(type_labels)
        urgency_labels = list(urgency_labels)
        empty = lambda: {"Accuracy": [], "Precision (macro)": [],
                         "Recall (macro)": [], "F1 (macro)": [], "F1 (weighted)": []}
        type_res, urg_res = empty(), empty()

        for seed in self.seeds:
            x_tr, x_te, yt_tr, yt_te, _, yu_te = train_test_split(
                texts, type_labels, urgency_labels,
                test_size=self.test_size, random_state=seed, stratify=type_labels)

            model = TextClassifier("type")
            model.train(x_tr, yt_tr)
            pred_type = list(model.predict_many(x_te))
            pred_urg = [assign_urgency(t, p) for t, p in zip(x_te, pred_type)]

            _score_predictions(type_res, yt_te, pred_type)
            _score_predictions(urg_res, yu_te, pred_urg)

        type_summary, type_runs = _summarize(type_res, self.seeds)
        urg_summary, urg_runs = _summarize(urg_res, self.seeds)
        return (type_summary, type_runs, yt_te, pred_type), (urg_summary, urg_runs, yu_te, pred_urg)

    # ------------------------------------------------------------------
    # Charts
    # ------------------------------------------------------------------
    def plot_confusion_matrix(self, y_true, y_pred, title, path, order=None):
        """Draw and save the confusion matrix (rows = true, columns = predicted)."""
        classes = order if order is not None else sorted(set(y_true))
        size = max(5, len(classes) * 0.9)
        fig, ax = plt.subplots(figsize=(size, size * 0.85))
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=classes, ax=ax, cmap="Blues",
            xticks_rotation=45, colorbar=False)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        return fig

    def plot_distribution(self, labels, title, path, order=None):
        """Bar chart showing how many examples each class has."""
        counts = pd.Series(labels).value_counts()
        if order is not None:
            counts = counts.reindex(order, fill_value=0)
        fig, ax = plt.subplots(figsize=(max(5, len(counts) * 0.9), 4))
        ax.bar(counts.index, counts.values, color="#4c72b0")
        ax.set_title(title)
        ax.set_ylabel("Number of reports")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        return fig
