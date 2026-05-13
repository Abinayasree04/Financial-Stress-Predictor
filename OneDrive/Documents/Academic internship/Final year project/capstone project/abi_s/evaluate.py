"""
evaluate.py
-----------
Loads the saved model and test sets, prints classification metrics,
saves a Confusion Matrix plot, and runs SHAP explainability on the
behavioral branch.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
import tensorflow as tf

from features import BEHAVIORAL_FEATURE_NAMES

MODELS_DIR = "models"
THRESHOLD  = 0.5


def evaluate():
    # ── 1. load artifacts ──────────────────────────────────────────────────
    print("Loading test arrays …")
    X_seq_te = np.load(os.path.join(MODELS_DIR, "X_seq_test.npy"))
    X_beh_te = np.load(os.path.join(MODELS_DIR, "X_beh_test.npy"))
    y_te     = np.load(os.path.join(MODELS_DIR, "y_test.npy"))

    print("Loading model …")
    model = tf.keras.models.load_model(
        os.path.join(MODELS_DIR, "stress_model.keras")
    )

    # ── 2. predictions ─────────────────────────────────────────────────────
    probs  = model.predict(
        {"seq_input": X_seq_te, "beh_input": X_beh_te}, verbose=0
    ).flatten()
    preds  = (probs >= THRESHOLD).astype(int)

    # ── 3. metrics ─────────────────────────────────────────────────────────
    acc  = accuracy_score(y_te, preds)
    prec = precision_score(y_te, preds, zero_division=0)
    rec  = recall_score(y_te, preds, zero_division=0)
    f1   = f1_score(y_te, preds, zero_division=0)
    auc  = roc_auc_score(y_te, probs)

    print("\n" + "=" * 45)
    print("  EVALUATION RESULTS")
    print("=" * 45)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print("=" * 45 + "\n")

    # ── 4. confusion matrix ────────────────────────────────────────────────
    cm = confusion_matrix(y_te, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Not Stressed", "Stressed"],
        yticklabels=["Not Stressed", "Stressed"],
    )
    ax.set_title("Confusion Matrix – Financial Stress Predictor", fontsize=13)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    cm_path = "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"✅  Confusion matrix saved → {cm_path}")

    # ── 5. SHAP on behavioral branch ───────────────────────────────────────
    try:
        import shap

        print("\nRunning SHAP KernelExplainer on behavioral features …")
        print("(This may take a minute for the background sample)")

        # lightweight predict wrapper – fix seq branch to test mean
        seq_mean = X_seq_te[:50].mean(axis=0, keepdims=True)
        seq_mean_rep = np.repeat(seq_mean, len(X_beh_te[:50]), axis=0)

        def beh_predict(X_beh_sample):
            seq_rep = np.repeat(seq_mean, len(X_beh_sample), axis=0)
            return model.predict(
                {"seq_input": seq_rep, "beh_input": X_beh_sample},
                verbose=0
            ).flatten()

        background  = shap.kmeans(X_beh_te[:100], 10)
        explainer   = shap.KernelExplainer(beh_predict, background)
        shap_values = explainer.shap_values(X_beh_te[:30], nsamples=100)

        # summary bar chart
        shap.summary_plot(
            shap_values, X_beh_te[:30],
            feature_names=BEHAVIORAL_FEATURE_NAMES,
            plot_type="bar",
            show=False,
        )
        plt.tight_layout()
        plt.savefig("shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("✅  SHAP summary plot saved → shap_summary.png")

    except Exception as e:
        print(f"⚠️  SHAP skipped: {e}")

    return acc, prec, rec, f1, auc


if __name__ == "__main__":
    evaluate()
