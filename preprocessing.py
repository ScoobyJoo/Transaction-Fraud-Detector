"""
preprocessing.py
Cleans raw transaction data and prepares it for feature engineering.
"""

import pandas as pd
import numpy as np


def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load a CSV and perform basic data cleaning:
      - Parse timestamps
      - Drop duplicates
      - Fill or drop missing values
      - Clip extreme outliers
    """
    df = pd.read_csv(path, parse_dates=["timestamp"])
    original_len = len(df)

    # Drop duplicate transaction IDs
    df = df.drop_duplicates(subset="transaction_id")

    # Drop rows missing critical fields
    critical_cols = ["amount", "user_id", "merchant_type", "is_fraud"]
    df = df.dropna(subset=critical_cols)

    # Fill optional numeric columns with median
    numeric_fill = ["location_deviation_km", "spend_ratio",
                    "failed_attempts", "txn_velocity_today"]
    for col in numeric_fill:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Clip amount outliers (keep within 99.5th percentile)
    upper = df["amount"].quantile(0.995)
    df["amount"] = df["amount"].clip(upper=upper)

    # Ensure non-negative values
    df["amount"] = df["amount"].clip(lower=0.01)
    df["failed_attempts"] = df["failed_attempts"].clip(lower=0)

    dropped = original_len - len(df)
    print(f"[preprocess] Loaded {original_len:,} rows → kept {len(df):,} "
          f"(dropped {dropped} duplicates/nulls)")
    return df.reset_index(drop=True)


def train_test_split_temporal(df: pd.DataFrame,
                               val_frac: float = 0.15,
                               test_frac: float = 0.15):
    """
    Temporal split: train on older data, validate and test on newer data.
    This mirrors real-world deployment where the model sees past data only.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    train_end = int(n * (1 - val_frac - test_frac))
    val_end   = int(n * (1 - test_frac))

    train = df.iloc[:train_end].copy()
    val   = df.iloc[train_end:val_end].copy()
    test  = df.iloc[val_end:].copy()

    print(f"[preprocess] Split → train {len(train):,} | "
          f"val {len(val):,} | test {len(test):,}")
    print(f"             Fraud rate: train {train['is_fraud'].mean()*100:.2f}% | "
          f"val {val['is_fraud'].mean()*100:.2f}% | "
          f"test {test['is_fraud'].mean()*100:.2f}%")
    return train, val, test
