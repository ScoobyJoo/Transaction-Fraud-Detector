"""
feature_engineering.py
Transforms cleaned transaction data into ML-ready feature matrices.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pickle
import os

CATEGORICAL_COLS = ["merchant_type"]
NUMERIC_COLS = [
    "amount",
    "hour",
    "day_of_week",
    "location_deviation_km",
    "spend_ratio",
    "failed_attempts",
    "txn_velocity_today",
    "is_odd_hour",
    "log_amount",
    "log_location_deviation",
    "high_value_flag",
    "foreign_atm_flag",
    "wire_crypto_flag",
    # merchant_type dummies are added dynamically — never include the raw string col
]

TARGET = "is_fraud"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to the dataframe."""
    df = df.copy()

    # Log transforms to handle skew
    df["log_amount"] = np.log1p(df["amount"])
    df["log_location_deviation"] = np.log1p(df["location_deviation_km"])

    # Binary flags
    df["high_value_flag"] = (df["amount"] > 5000).astype(int)
    df["foreign_atm_flag"] = (df["merchant_type"] == "atm_foreign").astype(int)
    df["wire_crypto_flag"] = (
        df["merchant_type"].isin(["wire_transfer", "crypto_exchange"])
    ).astype(int)

    return df


def build_feature_matrix(df: pd.DataFrame,
                          scaler: StandardScaler = None,
                          encoder: LabelEncoder = None,
                          fit: bool = False):
    """
    One-hot encode categoricals, scale numerics.
    Returns (X, y, fitted_scaler, fitted_encoder).
    Pass fit=True on training data; False on val/test.
    """
    df = engineer_features(df)

    # One-hot encode merchant type
    dummies = pd.get_dummies(df["merchant_type"], prefix="merchant", drop_first=False)
    df = pd.concat([df, dummies], axis=1)

    # Collect all feature columns: numerics + one-hot dummies (all bool/int, never object)
    merchant_dummies = [c for c in df.columns if c.startswith("merchant_")]
    candidate_cols = NUMERIC_COLS + merchant_dummies

    # Keep only columns that exist and are numeric (no stray string cols)
    feature_cols = [
        c for c in candidate_cols
        if c in df.columns and df[c].dtype.kind in ("i", "u", "f", "b")
    ]

    X = df[feature_cols].copy().fillna(0).astype(float)
    y = df[TARGET].values if TARGET in df.columns else None

    if fit:
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X.values), columns=feature_cols)
    else:
        if scaler is None:
            raise ValueError("Pass a fitted scaler for val/test data.")
        X_scaled = pd.DataFrame(scaler.transform(X.values), columns=feature_cols)

    return X_scaled, y, scaler, feature_cols


def save_artifacts(scaler, feature_cols, path="data/artifacts.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"scaler": scaler, "feature_cols": feature_cols}, f)
    print(f"[features] Saved preprocessing artifacts → {path}")


def load_artifacts(path="data/artifacts.pkl"):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["scaler"], obj["feature_cols"]
