import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_curve, auc, classification_report
)
import os

from load_data import load_raw_train
from encode_data import preprocess_and_encode


# ── Metric computation ────────────────────────────────────────────────────────

def compute_metrics(model, X_test, y_test, needs_scaling=False, scaler=None):
    """
    Computes a full set of evaluation metrics for a binary classifier.

    Args:
        model         : trained sklearn-compatible model
        X_test        : raw (unscaled) test features
        y_test        : true binary labels
        needs_scaling : set True for Logistic Regression
        scaler        : fitted StandardScaler (required if needs_scaling=True)

    Returns:
        dict with keys: accuracy, f1, precision, recall,
                        cm, y_prob, y_pred, report
    """
    X_eval = scaler.transform(X_test) if (needs_scaling and scaler) else X_test
    y_pred = model.predict(X_eval)
    y_prob = model.predict_proba(X_eval)[:, 1]

    return {
        "accuracy"  : accuracy_score(y_test, y_pred),
        "f1"        : f1_score(y_test, y_pred, average="weighted"),
        "precision" : precision_score(y_test, y_pred, average="weighted",
                                      zero_division=0),
        "recall"    : recall_score(y_test, y_pred, average="weighted"),
        "cm"        : confusion_matrix(y_test, y_pred),
        "y_prob"    : y_prob,
        "y_pred"    : y_pred,
        "report"    : classification_report(y_test, y_pred,
                                            target_names=["Normal", "Attack"])
    }


# ── Plot helpers ──────────────────────────────────────────────────────────────

def plot_confusion_matrix(ax, cm, title, cmap="Blues"):
    """
    Renders a 2×2 confusion matrix with cell annotations.

    Cell meanings:
        TN (top-left)  : normal traffic correctly classified
        FP (top-right) : normal traffic wrongly flagged as attack
        FN (bot-left)  : real attacks missed by the model  ← most costly
        TP (bot-right) : attacks correctly detected
    """
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=13,
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("True Label",      fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Attack"])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_roc_curves(ax, y_test, prob_lr, prob_xgb):
    """
    Plots ROC curves for both models on the same axes.

    AUC interpretation:
        1.0  →  perfect classifier
        0.5  →  random guessing (dashed baseline)
        <0.5 →  worse than random
    """
    fpr_lr,  tpr_lr,  _ = roc_curve(y_test, prob_lr)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, prob_xgb)

    ax.plot(fpr_lr,  tpr_lr,  color="steelblue",  lw=2,
            label=f"Logistic Regression (AUC = {auc(fpr_lr,  tpr_lr ):.4f})")
    ax.plot(fpr_xgb, tpr_xgb, color="darkorange", lw=2,
            label=f"XGBoost             (AUC = {auc(fpr_xgb, tpr_xgb):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5)")

    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate",  fontsize=10)
    ax.set_title("ROC Curve Comparison", fontsize=12, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)


def plot_comparison_table(ax, m_lr, m_xgb):
    """
    Renders a side-by-side metric comparison table.
    The Winner column is highlighted in green.
    """
    ax.axis("off")
    cols = ["Metric", "Logistic Regression", "XGBoost", "Winner"]
    rows = []
    for key in ["accuracy", "f1", "precision", "recall"]:
        winner = "XGBoost" if m_xgb[key] > m_lr[key] else "Log. Reg."
        rows.append([key.capitalize(),
                     f"{m_lr[key]:.4f}",
                     f"{m_xgb[key]:.4f}",
                     winner])

    tbl = ax.table(cellText=rows, colLabels=cols,
                   cellLoc="center", loc="center",
                   bbox=[0, 0.15, 1, 0.72])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)

    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#2c3e50")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    for i in range(1, len(rows) + 1):
        tbl[i, 3].set_facecolor("#d4edda")

    ax.set_title("Model Performance Comparison",
                 fontsize=12, fontweight="bold", pad=20)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_full_evaluation():
    print("=" * 55)
    print("  IDS Full Evaluation — NSL-KDD Dataset")
    print("=" * 55)

    # 1. Data
    print("\n[1/5] Loading data...")
    X, y = preprocess_and_encode(load_raw_train())
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Test samples: {X_test.shape[0]}")

    # 2. Models
    print("\n[2/5] Loading saved models...")
    model_xgb = joblib.load("models/xgboost_model.pkl")
    model_lr  = joblib.load("models/logistic_model.pkl")
    scaler    = joblib.load("models/scaler.pkl")
    print("      OK")

    # 3. Metrics
    print("\n[3/5] Computing metrics...")
    m_xgb = compute_metrics(model_xgb, X_test, y_test)
    m_lr  = compute_metrics(model_lr,  X_test, y_test,
                            needs_scaling=True, scaler=scaler)

    print("\n-- Logistic Regression --")
    print(m_lr["report"])
    print("-- XGBoost --")
    print(m_xgb["report"])

    # 4. Plots
    print("\n[4/5] Generating plots...")
    fig = plt.figure(figsize=(18, 14))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    plot_confusion_matrix(fig.add_subplot(gs[0, 0]),
                          m_lr["cm"],
                          "Confusion Matrix — Logistic Regression",
                          cmap="Blues")
    plot_confusion_matrix(fig.add_subplot(gs[0, 1]),
                          m_xgb["cm"],
                          "Confusion Matrix — XGBoost",
                          cmap="Oranges")
    plot_comparison_table(fig.add_subplot(gs[0, 2]), m_lr, m_xgb)
    plot_roc_curves(fig.add_subplot(gs[1, :]),
                    y_test, m_lr["y_prob"], m_xgb["y_prob"])

    fig.suptitle("IDS Full Evaluation — NSL-KDD Dataset",
                 fontsize=16, fontweight="bold", y=0.98)

    os.makedirs("evaluation", exist_ok=True)
    plt.savefig("evaluation/full_evaluation.png", dpi=200, bbox_inches="tight")
    plt.close()

    # 5. Summary
    print("\n[5/5] Summary:")
    print(f"  {'Metric':<12} {'Logistic Reg.':>16} {'XGBoost':>10}")
    print(f"  {'-'*40}")
    for k in ["accuracy", "f1", "precision", "recall"]:
        print(f"  {k:<12} {m_lr[k]:>16.4f} {m_xgb[k]:>10.4f}")

    print("\n  Saved → evaluation/full_evaluation.png")
    print("=" * 55)


if __name__ == "__main__":
    run_full_evaluation()
