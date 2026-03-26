"""
train.py
Orchestrates data generation, preprocessing, feature engineering,
class-imbalance handling, model training, and model selection.
"""

import os
import sys
import numpy as np
import pandas as pd
from collections import Counter

# ---------------------------------------------------------------------------
# SMOTE — use imbalanced-learn if available, else a simple built-in version
# ---------------------------------------------------------------------------
try:
    from imblearn.over_sampling import SMOTE
    _HAS_IMBLEARN = True
except ImportError:
    _HAS_IMBLEARN = False

from sklearn.utils import resample

from data.simulate import simulate_transactions
from preprocessing import load_and_clean, train_test_split_temporal
from feature_engineering import build_feature_matrix, save_artifacts
from model import get_model, save_model
from evaluate import evaluate_model


# ---------------------------------------------------------------------------
# Simple SMOTE fallback
# ---------------------------------------------------------------------------
def _simple_oversample(X, y, seed=42):
    """Duplicate minority class with small Gaussian noise (poor-man's SMOTE)."""
    X = np.array(X)
    y = np.array(y)
    counts = Counter(y)
    minority_cls = min(counts, key=counts.get)
    majority_cls = max(counts, key=counts.get)

    X_min = X[y == minority_cls]
    y_min = y[y == minority_cls]
    n_to_add = counts[majority_cls] - counts[minority_cls]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X_min), size=n_to_add)
    X_syn = X_min[idx] + rng.normal(0, 0.05, size=(n_to_add, X_min.shape[1]))
    y_syn = np.full(n_to_add, minority_cls)

    X_res = np.vstack([X, X_syn])
    y_res = np.concatenate([y, y_syn])

    # Shuffle
    perm = rng.permutation(len(X_res))
    return X_res[perm], y_res[perm]


def handle_imbalance(X_train, y_train):
    print(f"[train] Class distribution before resampling: {Counter(y_train)}")

    if _HAS_IMBLEARN:
        sm = SMOTE(random_state=42, k_neighbors=5)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        method = "SMOTE (imbalanced-learn)"
    else:
        X_res, y_res = _simple_oversample(X_train, y_train)
        method = "simple oversample (fallback)"

    print(f"[train] After {method}: {Counter(y_res)}")
    return X_res, y_res


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def train(model_name: str = "random_forest",
          data_path: str = "data/transactions.csv",
          model_out: str = "data/model.pkl"):

    # 1. Generate data if not present
    if not os.path.exists(data_path):
        print("[train] No dataset found — simulating transactions…")
        df = simulate_transactions()
        os.makedirs("data", exist_ok=True)
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path, parse_dates=["timestamp"])
        print(f"[train] Loaded {len(df):,} rows from {data_path}")

    # 2. Clean
    df = load_and_clean(data_path)

    # 3. Temporal split
    train_df, val_df, test_df = train_test_split_temporal(df)

    # 4. Feature engineering
    X_train, y_train, scaler, feature_cols = build_feature_matrix(train_df, fit=True)
    X_val,   y_val,   _,      _            = build_feature_matrix(val_df,   scaler=scaler)
    X_test,  y_test,  _,      _            = build_feature_matrix(test_df,  scaler=scaler)

    # Save preprocessing artifacts
    save_artifacts(scaler, feature_cols)

    # 5. Handle class imbalance
    X_res, y_res = handle_imbalance(X_train.values, y_train)

    # 6. Train selected model
    print(f"\n[train] Training model: {model_name}")
    clf = get_model(model_name)
    clf.fit(X_res, y_res)

    # 7. Evaluate on validation set
    print("\n--- Validation set ---")
    evaluate_model(clf, X_val, y_val, split_name="Validation")

    # 8. Evaluate on held-out test set
    print("\n--- Test set ---")
    metrics = evaluate_model(clf, X_test, y_test, split_name="Test")

    # 9. Save model
    save_model(clf, model_out)

    # 10. Compare all models (optional flag)
    if "--compare" in sys.argv:
        compare_models(X_res, y_res, X_val, y_val)

    return clf, metrics


def compare_models(X_train, y_train, X_val, y_val):
    """Quick comparison across all registered models."""
    from model import MODELS
    from evaluate import evaluate_model

    print("\n" + "="*60)
    print("MODEL COMPARISON (validation set)")
    print("="*60)
    results = []
    for name, clf in MODELS.items():
        print(f"\n  Training {name}…")
        clf.fit(X_train, y_train)
        m = evaluate_model(clf, X_val, y_val, split_name=name, verbose=False)
        results.append({"model": name, **m})

    df = pd.DataFrame(results).sort_values("f1", ascending=False)
    print("\n" + df.to_string(index=False))
    df.to_csv("data/model_comparison.csv", index=False)
    print("\n[compare] Saved → data/model_comparison.csv")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train the fraud detection model")
    parser.add_argument("--model", default="random_forest",
                        choices=["logistic_regression", "decision_tree",
                                 "random_forest", "gradient_boosting"])
    parser.add_argument("--compare", action="store_true",
                        help="Also compare all models and save results")
    args = parser.parse_args()

    if args.compare:
        sys.argv.append("--compare")

    train(model_name=args.model)
