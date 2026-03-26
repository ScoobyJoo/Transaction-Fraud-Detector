"""
evaluate.py
Computes and prints all relevant fraud-detection metrics.
Also generates a visual report (confusion matrix + ROC curve).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(clf, X, y, split_name="Test", verbose=True, save_plots=True):
    """
    Full evaluation: prints metrics and saves plots to data/.
    Returns a dict of key metrics.
    """
    y_pred = clf.predict(X)
    y_prob = clf.predict_proba(X)[:, 1]

    prec   = precision_score(y, y_pred, zero_division=0)
    rec    = recall_score(y, y_pred, zero_division=0)
    f1     = f1_score(y, y_pred, zero_division=0)
    roc    = roc_auc_score(y, y_prob)
    ap     = average_precision_score(y, y_prob)
    cm     = confusion_matrix(y, y_pred)

    if verbose:
        print(f"\n{'='*50}")
        print(f"  {split_name} Results")
        print(f"{'='*50}")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}   ← most important for fraud")
        print(f"  F1 Score  : {f1:.4f}")
        print(f"  ROC-AUC   : {roc:.4f}")
        print(f"  Avg Prec  : {ap:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
        print(f"  FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")
        print(f"\nClassification Report:\n")
        print(classification_report(y, y_pred, target_names=["Legit", "Fraud"]))

    if save_plots and split_name == "Test":
        _plot_report(y, y_pred, y_prob, cm, roc, f1, split_name)

    return {"precision": prec, "recall": rec, "f1": f1,
            "roc_auc": roc, "avg_precision": ap}


def _plot_report(y, y_pred, y_prob, cm, roc_auc, f1, split_name):
    """Save a 4-panel evaluation figure."""
    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f"Fraud Detection — {split_name} Evaluation", fontsize=15, y=1.01)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # --- 1. Confusion Matrix ---
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0, 1]); ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Predicted Legit", "Predicted Fraud"])
    ax1.set_yticklabels(["Actual Legit", "Actual Fraud"])
    plt.setp(ax1.get_xticklabels(), rotation=15, ha="right")
    for i in range(2):
        for j in range(2):
            ax1.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                     color="white" if cm[i,j] > cm.max()/2 else "black", fontsize=13)
    ax1.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax1, fraction=0.046)

    # --- 2. ROC Curve ---
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y, y_prob)
    ax2.plot(fpr, tpr, lw=2, color="#2563eb", label=f"AUC = {roc_auc:.3f}")
    ax2.plot([0, 1], [0, 1], "k--", lw=1)
    ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curve"); ax2.legend(loc="lower right")
    ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])

    # --- 3. Precision-Recall Curve ---
    ax3 = fig.add_subplot(gs[1, 0])
    prec_c, rec_c, thresholds = precision_recall_curve(y, y_prob)
    ap = average_precision_score(y, y_prob)
    ax3.plot(rec_c, prec_c, lw=2, color="#16a34a", label=f"AP = {ap:.3f}")
    ax3.set_xlabel("Recall"); ax3.set_ylabel("Precision")
    ax3.set_title("Precision-Recall Curve"); ax3.legend()
    ax3.set_xlim([0, 1]); ax3.set_ylim([0, 1.02])

    # --- 4. Fraud probability distribution ---
    ax4 = fig.add_subplot(gs[1, 1])
    legit_probs = y_prob[y == 0]
    fraud_probs = y_prob[y == 1]
    bins = np.linspace(0, 1, 40)
    ax4.hist(legit_probs, bins=bins, alpha=0.6, color="#3b82f6", label="Legit", density=True)
    ax4.hist(fraud_probs, bins=bins, alpha=0.6, color="#ef4444", label="Fraud", density=True)
    ax4.axvline(0.5, color="black", linestyle="--", lw=1, label="Threshold 0.5")
    ax4.set_xlabel("Predicted Fraud Probability")
    ax4.set_ylabel("Density")
    ax4.set_title("Score Distribution")
    ax4.legend()

    plt.tight_layout()
    out = "data/evaluation_report.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Saved report → {out}")


def plot_feature_importance(clf, feature_cols, top_n=15):
    """Bar chart of top feature importances (Random Forest / GBM)."""
    if not hasattr(clf, "feature_importances_"):
        print("[evaluate] Model has no feature_importances_ — skipping plot.")
        return

    importances = clf.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    names = [feature_cols[i] for i in idx]
    vals  = importances[idx]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#ef4444" if v > vals[0]*0.5 else "#3b82f6" for v in vals]
    ax.barh(names[::-1], vals[::-1], color=colors[::-1])
    ax.set_xlabel("Importance")
    ax.set_title("Top Feature Importances")
    plt.tight_layout()
    out = "data/feature_importance.png"
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"[evaluate] Saved feature importance → {out}")
