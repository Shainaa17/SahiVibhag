import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

ROOT = Path("UCS551_SahiVibhag")
PROC = ROOT / "02_processed_dataset"
RES = ROOT / "08_experimental_results"
TABLES = RES / "tables"
FIGS = RES / "figures"

PALETTE = [
    "#1f4e79",
    "#2e86ab",
    "#e07a5f",
    "#3d9970",
    "#8e6c88",
    "#d4a017",
    "#5c6b73",
    "#c44536",
]

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": True,
    "legend.fontsize": 8.5,
})


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12, 3.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.grid(False)
    boxes = [
        ("1. PIB Scraper\n(Hindi + Punjabi)\n2023–2026", 0.3, PALETTE[0]),
        ("2. Cleaning &\nIndic Tokenizer\nNFC + Masking", 2.25, PALETTE[1]),
        ("3. Temporal Split\nTrain / Val / Test\nNo Leakage", 4.2, PALETTE[3]),
        ("4. Features &\nSelection\nBoW/TF-IDF/SVD", 6.15, PALETTE[4]),
        ("5. ML & Scratch\nNumPy DNN\n6 Optimizers", 8.1, PALETTE[2]),
        ("6. Evaluation &\nError Analysis\nTables + Plots", 10.05, PALETTE[5]),
    ]
    for label, x, color in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, 0.8), 1.65, 1.4, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=color, edgecolor="white", linewidth=1.5
        )
        ax.add_patch(rect)
        ax.text(x + 0.825, 1.5, label, ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    for x in [1.95, 3.9, 5.85, 7.8, 9.75]:
        ax.annotate("", xy=(x + 0.3, 1.5), xytext=(x, 1.5), arrowprops=dict(arrowstyle="->", lw=2, color="#333333"))
    ax.set_title("SahiVibhag End-to-End Pipeline", fontsize=13, fontweight="bold", y=0.95)
    plt.tight_layout()
    fig.savefig(FIGS / "01_pipeline_diagram.png", bbox_inches="tight")
    plt.close(fig)


def fig_class_dist():
    df = pd.read_csv(TABLES / "dataset_summary.csv")
    x = np.arange(len(df))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - w, df["hi_train"], w, label="Hindi Train (2023-2025)", color=PALETTE[0])
    ax.bar(x, df["hi_val"], w, label="Hindi Val (Jan-Jun 2026)", color=PALETTE[1])
    ax.bar(x + w, df["hi_test"], w, label="Hindi Test (Jul-Dec 2026)", color=PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels(df["class"], rotation=22, ha="right")
    ax.set_ylabel("Number of Releases")
    ax.set_title("Hindi Class Distribution Across Temporal Splits")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGS / "02_class_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_text_lengths():
    hi = pd.read_csv(PROC / "hindi_processed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(hi["word_len"].clip(upper=400), bins=35, color=PALETTE[0], edgecolor="white", alpha=0.9)
    axes[0].axvline(hi["word_len"].median(), color=PALETTE[2], linestyle="--", lw=2, label=f"Median={hi['word_len'].median():.0f}")
    axes[0].set_title("Word Length Distribution (Hindi)")
    axes[0].set_xlabel("Words (title + first 5 sentences)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    order = sorted(hi["ministry"].unique())
    data = [hi[hi["ministry"] == c]["word_len"].clip(upper=400).values for c in order]
    bp = axes[1].boxplot(data, tick_labels=[c[:10] for c in order], patch_artist=True)
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[1].set_title("Word Length by Ministry")
    axes[1].set_ylabel("Words")
    axes[1].tick_params(axis="x", rotation=28)
    plt.tight_layout()
    fig.savefig(FIGS / "03_text_lengths.png", bbox_inches="tight")
    plt.close(fig)


def fig_optimizers():
    hist = json.loads((RES / "optimizer_histories.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for i, (name, h) in enumerate(hist.items()):
        c = PALETTE[i % len(PALETTE)]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], label=name, color=c, lw=1.9)
        axes[1].plot(ep, h["val_f1"], label=name, color=c, lw=1.9)
    axes[0].set_title("Optimizer Convergence: Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[1].set_title("Optimizer Convergence: Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGS / "04_optimizer_convergence.png", bbox_inches="tight")
    plt.close(fig)


def fig_train_val_loss():
    hist = json.loads((RES / "regularization_histories.json").read_text(encoding="utf-8"))
    base = hist["Overfitting Baseline"]
    comb = hist["Combined (L2+Dropout+ES)"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ep1 = np.arange(1, len(base["train_loss"]) + 1)
    axes[0].plot(ep1, base["train_loss"], label="Train Loss", color=PALETTE[0], lw=2)
    axes[0].plot(ep1, base["val_loss"], label="Validation Loss", color=PALETTE[2], lw=2)
    axes[0].set_title("Overfitting Baseline")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    ep2 = np.arange(1, len(comb["train_loss"]) + 1)
    axes[1].plot(ep2, comb["train_loss"], label="Train Loss", color=PALETTE[0], lw=2)
    axes[1].plot(ep2, comb["val_loss"], label="Validation Loss", color=PALETTE[3], lw=2)
    axes[1].set_title("Regularized (L2 + Dropout + Early Stop)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGS / "05_train_vs_val_loss.png", bbox_inches="tight")
    plt.close(fig)


def fig_activations():
    hist = json.loads((RES / "activation_histories.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, (name, h) in enumerate(hist.items()):
        c = PALETTE[i % len(PALETTE)]
        ep = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["val_loss"], label=name, color=c, lw=2)
        axes[1].plot(ep, h["val_f1"], label=name, color=c, lw=2)
    axes[0].set_title("Activation Functions: Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[1].set_title("Activation Functions: Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGS / "06_activations.png", bbox_inches="tight")
    plt.close(fig)


def fig_lr():
    hist = json.loads((RES / "lr_histories.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for i, (lr, h) in enumerate(hist.items()):
        ax.plot(np.arange(1, len(h["val_loss"]) + 1), h["val_loss"], label=f"lr={lr}", color=PALETTE[i % len(PALETTE)], lw=2)
    ax.set_title("Learning Rate Sweep (Adam, Validation Loss)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGS / "07_learning_rate.png", bbox_inches="tight")
    plt.close(fig)


def fig_bs():
    hist = json.loads((RES / "bs_histories.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for i, (bs, h) in enumerate(hist.items()):
        ax.plot(np.arange(1, len(h["val_f1"]) + 1), h["val_f1"], label=f"batch={bs}", color=PALETTE[i % len(PALETTE)], lw=2)
    ax.set_title("Batch Size Sweep (Adam, Validation Macro F1)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Macro F1")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGS / "08_batch_size.png", bbox_inches="tight")
    plt.close(fig)


def fig_reg():
    df = pd.read_csv(TABLES / "regularization_comparison.csv")
    x = np.arange(len(df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    ax.bar(x - w / 2, df["final_train_acc"], w, label="Train Accuracy", color=PALETTE[0])
    ax.bar(x + w / 2, df["test_accuracy"], w, label="Test Accuracy", color=PALETTE[3])
    ax.set_xticks(x)
    ax.set_xticklabels(df["method"], rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title("Regularization Comparison: Train vs Test Accuracy")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGS / "09_regularization.png", bbox_inches="tight")
    plt.close(fig)


def fig_ml_vs_dnn():
    df = pd.read_csv(TABLES / "final_leaderboard.csv")
    x = np.arange(len(df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.bar(x - w / 2, df["accuracy"], w, label="Accuracy", color=PALETTE[0])
    ax.bar(x + w / 2, df["macro_f1"], w, label="Macro F1", color=PALETTE[2])
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=26, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Traditional ML vs Scratch NumPy DNN (Independent Test Set)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGS / "10_ml_vs_dnn.png", bbox_inches="tight")
    plt.close(fig)


def fig_time():
    df = pd.read_csv(TABLES / "final_leaderboard.csv")
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    y = np.arange(len(df))
    colors = [PALETTE[2] if "DNN" in m else PALETTE[1] for m in df["model"]]
    ax.barh(y, df["train_time_s"], color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(df["model"])
    ax.set_xlabel("Training Time (seconds)")
    ax.set_title("Training Time Comparison Across Models")
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(FIGS / "11_training_time.png", bbox_inches="tight")
    plt.close(fig)


def fig_cms():
    cm_ml = pd.read_csv(TABLES / "cm_best_ml.csv", index_col=0)
    cm_dnn = pd.read_csv(TABLES / "cm_best_dnn.csv", index_col=0)
    labels = [c[:10] for c in cm_ml.columns]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    for ax, cm, title in [(axes[0], cm_ml.values, "Best ML Model"), (axes[1], cm_dnn.values, "Best Scratch DNN")]:
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix: {title}")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIGS / "12_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def fig_roc():
    ml_data = np.load(RES / "best_ml_eval.npz", allow_pickle=True)
    dnn_data = np.load(RES / "best_dnn_eval.npz", allow_pickle=True)
    classes = list(ml_data["classes"])
    n = len(classes)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    for ax, d, title in [(axes[0], ml_data, f"ROC (OvR): {ml_data['model_name'][0]}"), (axes[1], dnn_data, "ROC (OvR): Best Scratch DNN")]:
        yb = label_binarize(d["y_true"], classes=list(range(n)))
        ys = d["y_score"]
        for i in range(n):
            fpr, tpr, _ = roc_curve(yb[:, i], ys[:, i])
            ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], lw=1.5, label=f"{classes[i][:10]} ({auc(fpr, tpr):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=7.2, loc="lower right")
    plt.tight_layout()
    fig.savefig(FIGS / "13_roc_curves.png", bbox_inches="tight")
    plt.close(fig)


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    for fn in [
        fig_pipeline,
        fig_class_dist,
        fig_text_lengths,
        fig_optimizers,
        fig_train_val_loss,
        fig_activations,
        fig_lr,
        fig_bs,
        fig_reg,
        fig_ml_vs_dnn,
        fig_time,
        fig_cms,
        fig_roc,
    ]:
        fn()
    print("Generated 13 figures in", FIGS)


if __name__ == "__main__":
    main()
