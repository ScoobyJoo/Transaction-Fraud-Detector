"""
predict.py
Command-line and programmatic interface for fraud prediction.
"""

import json
import argparse
import pandas as pd

from model import load_model
from feature_engineering import load_artifacts, engineer_features
from rules import apply_rules, hybrid_decision


def predict_transaction(transaction: dict,
                         model_path: str = "data/model.pkl",
                         artifacts_path: str = "data/artifacts.pkl") -> dict:
    """
    Predict fraud probability for a single transaction dict.
    Returns the full hybrid decision.
    """
    clf = load_model(model_path)
    scaler, feature_cols = load_artifacts(artifacts_path)

    # Build a one-row DataFrame
    df = pd.DataFrame([transaction])

    # Engineer features
    df = engineer_features(df)

    # One-hot encode merchant_type
    dummies = pd.get_dummies(df["merchant_type"], prefix="merchant")
    df = pd.concat([df, dummies], axis=1)

    # Align to training columns (fill missing with 0)
    X = df.reindex(columns=feature_cols, fill_value=0).astype(float)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_cols)

    prob = clf.predict_proba(X_scaled)[0, 1]

    rule_result = apply_rules(transaction)
    decision = hybrid_decision(prob, rule_result)
    return decision


def predict_batch(csv_path: str,
                  output_path: str = "data/predictions.csv",
                  model_path: str = "data/model.pkl",
                  artifacts_path: str = "data/artifacts.pkl"):
    """Score an entire CSV file and write predictions."""
    clf = load_model(model_path)
    scaler, feature_cols = load_artifacts(artifacts_path)

    df = pd.read_csv(csv_path)
    from feature_engineering import engineer_features
    df = engineer_features(df)

    dummies = pd.get_dummies(df["merchant_type"], prefix="merchant")
    df = pd.concat([df, dummies], axis=1)

    X = df.reindex(columns=feature_cols, fill_value=0).astype(float)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=feature_cols)

    probs = clf.predict_proba(X_scaled)[:, 1]
    preds = (probs >= 0.42).astype(int)

    df["fraud_probability"] = probs.round(4)
    df["predicted_fraud"]   = preds
    df[["transaction_id", "fraud_probability", "predicted_fraud"]].to_csv(
        output_path, index=False
    )
    print(f"[predict] Scored {len(df):,} transactions → {output_path}")
    print(f"          Flagged {preds.sum():,} as fraud ({preds.mean()*100:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict fraud for a transaction")
    parser.add_argument("--batch", type=str, help="Path to CSV for batch scoring")
    parser.add_argument("--json",  type=str, help="JSON string of a single transaction")
    args = parser.parse_args()

    if args.batch:
        predict_batch(args.batch)
    elif args.json:
        txn = json.loads(args.json)
        result = predict_transaction(txn)
        print(json.dumps(result, indent=2))
    else:
        # Demo transaction
        demo = {
            "amount": 7800,
            "merchant_type": "wire_transfer",
            "hour": 2,
            "day_of_week": 6,
            "location_deviation_km": 3200,
            "avg_user_spend": 95,
            "spend_ratio": 82,
            "is_odd_hour": 1,
            "failed_attempts": 4,
            "txn_velocity_today": 12,
        }
        print("Demo transaction:")
        print(json.dumps(demo, indent=2))
        result = predict_transaction(demo)
        print("\nDecision:")
        print(json.dumps(result, indent=2))
