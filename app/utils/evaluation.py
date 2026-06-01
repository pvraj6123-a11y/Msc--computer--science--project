"""
utils/evaluation.py
-------------------
Reusable evaluation helpers: metrics computation, confusion-matrix plots,
and comparative bar charts.  All figures are saved to disk rather than
displayed interactively so that training scripts and notebooks can run
headlessly in CI/server environments.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless backend — must be set before pyplot import
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "static", "figures")
LOGS_DIR    = os.path.join(os.path.dirname(__file__), "..", "logs")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(LOGS_DIR,    exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Core metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, model_name: str = "model") -> dict:
    """
    Computes accuracy, precision, recall, F1 (macro) and returns a dict.
    Also prints the full sklearn classification report.

    Parameters
    ----------
    y_true : array-like  Ground-truth binary labels (0 / 1).
    y_pred : array-like  Predicted binary labels (0 / 1).
    model_name : str     Name shown in print output.

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1
    """
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)

    print(f"\n{'='*55}")
    print(f"  {model_name} — Evaluation Report")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred, target_names=["FAKE", "REAL"], zero_division=0))
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"{'='*55}\n")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Confusion matrix plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, model_name: str, save: bool = True):
    """
    Plots and optionally saves a seaborn confusion matrix.

    Parameters
    ----------
    y_true, y_pred : array-like
    model_name : str  Used in title and file name.
    save : bool       Write PNG to static/figures/.

    Returns
    -------
    str | None   Absolute path to saved file, or None.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["FAKE", "REAL"],
        yticklabels=["FAKE", "REAL"],
        ax=ax,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save:
        fname = os.path.join(FIGURES_DIR, f"cm_{model_name.lower().replace(' ', '_')}.png")
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"[Evaluation] Confusion matrix saved → {fname}")
        return fname

    plt.show()
    plt.close(fig)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 3. Comparison bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_model_comparison(results: dict, save: bool = True):
    """
    Plots a grouped bar chart comparing accuracy, precision, recall, F1
    across all models.

    Parameters
    ----------
    results : dict
        {model_name: {accuracy, precision, recall, f1}, ...}
    save : bool
        Write PNG to static/figures/model_comparison.png.

    Returns
    -------
    str | None
    """
    model_names = list(results.keys())
    metrics     = ["accuracy", "precision", "recall", "f1"]
    colors      = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    x      = np.arange(len(model_names))
    width  = 0.18
    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[m][metric] for m in model_names]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(), color=color, alpha=0.88)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

    ax.set_xlabel("Model", fontsize=13)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_title("Model Comparison — Fake News Detection", fontsize=15, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names, fontsize=12)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save:
        fname = os.path.join(FIGURES_DIR, "model_comparison.png")
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"[Evaluation] Comparison chart saved → {fname}")
        return fname

    plt.show()
    plt.close(fig)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 4. Training history plot (for LSTM / BERT fine-tuning)
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history, model_name: str, save: bool = True):
    """
    Plots train/val accuracy and loss curves from a Keras History object
    (or a plain dict with the same keys).

    Parameters
    ----------
    history : keras.callbacks.History or dict
    model_name : str
    save : bool
    """
    if hasattr(history, "history"):
        hist = history.history
    else:
        hist = history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    axes[0].plot(hist.get("accuracy", []), label="Train Acc", linewidth=2)
    axes[0].plot(hist.get("val_accuracy", []), label="Val Acc", linewidth=2, linestyle="--")
    axes[0].set_title(f"{model_name} — Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.5)

    # Loss
    axes[1].plot(hist.get("loss", []), label="Train Loss", linewidth=2, color="#C44E52")
    axes[1].plot(hist.get("val_loss", []), label="Val Loss", linewidth=2, color="#C44E52", linestyle="--")
    axes[1].set_title(f"{model_name} — Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.5)

    plt.tight_layout()

    if save:
        fname = os.path.join(FIGURES_DIR, f"history_{model_name.lower().replace(' ', '_')}.png")
        fig.savefig(fname, dpi=150)
        plt.close(fig)
        print(f"[Evaluation] Training history saved → {fname}")
        return fname

    plt.show()
    plt.close(fig)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 5. Log serialiser
# ─────────────────────────────────────────────────────────────────────────────

def save_results_log(results: dict, filename: str = "training_results.json"):
    """
    Persists a results dict (model_name → metrics) to logs/filename as JSON.

    Parameters
    ----------
    results : dict
    filename : str
    """
    path = os.path.join(LOGS_DIR, filename)

    # Convert numpy floats → Python floats for JSON serialisation
    serialisable = {
        model: {k: float(v) for k, v in metrics.items()}
        for model, metrics in results.items()
    }

    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)

    print(f"[Evaluation] Results log saved → {path}")
    return path
