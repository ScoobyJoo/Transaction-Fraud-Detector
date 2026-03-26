"""
main.py
End-to-end runner: simulate → preprocess → train → evaluate → predict demo.
Run this file to see the full pipeline in action.

Usage:
  python main.py                         # full pipeline (random_forest)
  python main.py --model gradient_boosting
  python main.py --compare               # benchmark all models
  python main.py --skip-train            # skip training, load existing model
"""

import os
import sys
import json
import argparse


def main():
    parser = argparse.ArgumentParser(description="Fraud Detection — full pipeline")
    parser.add_argument("--model", default="random_forest",
                        choices=["logistic_regression", "decision_tree",
                                 "random_forest", "gradient_boosting"])
    parser.add_argument("--compare",    action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    banner("FRAUD DETECTION SYSTEM — END-TO-END PIPELINE")

    # ------------------------------------------------------------------
    # Step 1: Generate / load data
    # ------------------------------------------------------------------
    section("1. Data Simulation")
    from data.simulate import simulate_transactions
    import os, pandas as pd

    data_path = "data/transactions.csv"
    if not os.path.exists(data_path):
        df = simulate_transactions(n_transactions=50_000)
        os.makedirs("data", exist_ok=True)
        df.to_csv(data_path, index=False)
        print(f"  Saved → {data_path}")
    else:
        df = pd.read_csv(data_path)
        print(f"  Loaded {len(df):,} existing rows from {data_path}")

    # ------------------------------------------------------------------
    # Step 2: Preprocess
    # ------------------------------------------------------------------
    section("2. Preprocessing")
    from preprocessing import load_and_clean, train_test_split_temporal
    df_clean = load_and_clean(data_path)
    train_df, val_df, test_df = train_test_split_temporal(df_clean)

    # ------------------------------------------------------------------
    # Step 3: Feature engineering
    # ------------------------------------------------------------------
    section("3. Feature Engineering")
    from feature_engineering import build_feature_matrix, save_artifacts
    X_train, y_train, scaler, feature_cols = build_feature_matrix(train_df, fit=True)
    X_val,   y_val,   _,      _            = build_feature_matrix(val_df,   scaler=scaler)
    X_test,  y_test,  _,      _            = build_feature_matrix(test_df,  scaler=scaler)
    save_artifacts(scaler, feature_cols)
    print(f"  Feature matrix: {X_train.shape[0]:,} train rows × {X_train.shape[1]} features")

    # ------------------------------------------------------------------
    # Step 4: Handle class imbalance
    # ------------------------------------------------------------------
    section("4. Class Imbalance (SMOTE / oversample)")
    from train import handle_imbalance
    X_res, y_res = handle_imbalance(X_train.values, y_train)

    # ------------------------------------------------------------------
    # Step 5: Train
    # ------------------------------------------------------------------
    section(f"5. Model Training  [{args.model}]")
    from model import get_model, save_model, load_model

    model_path = "data/model.pkl"
    if args.skip_train and os.path.exists(model_path):
        clf = load_model(model_path)
        print(f"  Loaded existing model from {model_path}")
    else:
        clf = get_model(args.model)
        clf.fit(X_res, y_res)
        save_model(clf, model_path)

    # ------------------------------------------------------------------
    # Step 6: Evaluate
    # ------------------------------------------------------------------
    section("6. Evaluation")
    from evaluate import evaluate_model, plot_feature_importance
    print("\n  --- Validation ---")
    evaluate_model(clf, X_val, y_val, split_name="Validation", save_plots=False)
    print("\n  --- Test (held-out) ---")
    metrics = evaluate_model(clf, X_test, y_test, split_name="Test", save_plots=True)
    plot_feature_importance(clf, feature_cols)

    # ------------------------------------------------------------------
    # Step 7: Compare all models
    # ------------------------------------------------------------------
    if args.compare:
        section("7. Model Comparison")
        from train import compare_models
        compare_models(X_res, y_res, X_val.values, y_val)

    # ------------------------------------------------------------------
    # Step 8: Demo prediction
    # ------------------------------------------------------------------
    section("8. Demo Prediction")
    from predict import predict_transaction

    cases = [
        {
            "label": "Suspicious wire transfer at 2 AM",
            "txn": {
                "amount": 7800,
                "merchant_type": "wire_transfer",
                "hour": 2,
                "day_of_week": 6,
                "location_deviation_km": 3200,
                "avg_user_spend": 95,
                "spend_ratio": 82.1,
                "is_odd_hour": 1,
                "failed_attempts": 4,
                "txn_velocity_today": 12,
            },
        },
        {
            "label": "Normal grocery purchase",
            "txn": {
                "amount": 42,
                "merchant_type": "grocery",
                "hour": 11,
                "day_of_week": 2,
                "location_deviation_km": 3,
                "avg_user_spend": 80,
                "spend_ratio": 0.53,
                "is_odd_hour": 0,
                "failed_attempts": 0,
                "txn_velocity_today": 2,
            },
        },
        {
            "label": "Foreign ATM — borderline case",
            "txn": {
                "amount": 250,
                "merchant_type": "atm_foreign",
                "hour": 14,
                "day_of_week": 4,
                "location_deviation_km": 1800,
                "avg_user_spend": 120,
                "spend_ratio": 2.1,
                "is_odd_hour": 0,
                "failed_attempts": 1,
                "txn_velocity_today": 3,
            },
        },
    ]

    for case in cases:
        print(f"\n  [{case['label']}]")
        result = predict_transaction(case["txn"])
        decision = result["final_decision"].upper()
        ml_pct   = f"{result['ml_probability']*100:.1f}%"
        rules    = result["triggered_rules"] or ["none"]
        print(f"    Decision     : {decision}")
        print(f"    ML prob      : {ml_pct}")
        print(f"    Rules fired  : {', '.join(rules)}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    section("Done")
    print(f"  F1 Score : {metrics['f1']:.4f}")
    print(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")
    print()
    print("  Outputs saved to data/:")
    print("    transactions.csv       — raw synthetic dataset")
    print("    model.pkl              — trained model")
    print("    artifacts.pkl          — scaler + feature list")
    print("    evaluation_report.png  — confusion matrix, ROC, PR curves")
    print("    feature_importance.png — top feature importances")
    print()
    print("  To start the API:  python api.py")
    print("  To score a batch:  python predict.py --batch data/transactions.csv")


def banner(text):
    w = 60
    print("\n" + "="*w)
    print(f"  {text}")
    print("="*w)


def section(text):
    print(f"\n{'─'*50}")
    print(f"  {text}")
    print(f"{'─'*50}")


if __name__ == "__main__":
    main()
