"""
simulate.py
Generates a synthetic financial transaction dataset with realistic fraud patterns.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

MERCHANT_TYPES = [
    "grocery", "restaurant", "gas_station", "online_retail",
    "pharmacy", "electronics", "atm_domestic", "wire_transfer",
    "crypto_exchange", "atm_foreign",
]

MERCHANT_FRAUD_RATES = {
    "grocery": 0.005,
    "restaurant": 0.008,
    "gas_station": 0.012,
    "online_retail": 0.03,
    "pharmacy": 0.01,
    "electronics": 0.04,
    "atm_domestic": 0.02,
    "wire_transfer": 0.12,
    "crypto_exchange": 0.18,
    "atm_foreign": 0.22,
}


def simulate_transactions(n_users=500, n_transactions=50000, fraud_rate=0.017, seed=42):
    """
    Simulate a realistic transaction dataset.

    Returns a pandas DataFrame with features and a binary 'is_fraud' label.
    """
    np.random.seed(seed)
    random.seed(seed)

    # --- Build user profiles ---
    users = {}
    for uid in range(n_users):
        users[uid] = {
            "avg_amount": np.random.lognormal(mean=4.5, sigma=1.0),   # ~$90 median
            "home_lat": np.random.uniform(25, 50),
            "home_lon": np.random.uniform(-120, -70),
            "typical_hours": np.random.choice(range(7, 23), size=5).tolist(),
        }

    records = []
    start_date = datetime(2024, 1, 1)

    for i in range(n_transactions):
        uid = random.randint(0, n_users - 1)
        user = users[uid]
        merchant = random.choices(
            MERCHANT_TYPES,
            weights=[10, 12, 8, 15, 6, 5, 8, 3, 2, 2]
        )[0]

        # Base fraud probability
        base_fraud = MERCHANT_FRAUD_RATES[merchant]
        is_fraud = np.random.random() < base_fraud

        # Timestamp
        days_offset = random.randint(0, 364)
        if is_fraud:
            hour = random.choices(range(24), weights=[4,4,4,4,2,1,1,1,2,3,3,3,3,3,3,3,3,3,3,3,3,3,4,4])[0]
        else:
            hour = random.choices(
                range(24),
                weights=[1,1,1,1,1,2,3,5,8,8,8,8,8,8,8,8,7,6,5,4,3,2,2,1]
            )[0]
        minute = random.randint(0, 59)
        ts = start_date + timedelta(days=days_offset, hours=hour, minutes=minute)

        # Amount
        if is_fraud:
            amount = np.random.choice([
                np.random.uniform(1, 20),           # card testing
                np.random.lognormal(7.5, 0.8),      # large purchase
                user["avg_amount"] * np.random.uniform(5, 20),
            ], p=[0.2, 0.4, 0.4])
        else:
            amount = max(1.0, np.random.lognormal(
                mean=np.log(user["avg_amount"]), sigma=0.6
            ))

        amount = round(amount, 2)

        # Location
        if is_fraud and np.random.random() < 0.6:
            lat = np.random.uniform(25, 50)
            lon = np.random.uniform(-120, -70)
        else:
            lat = user["home_lat"] + np.random.normal(0, 0.5)
            lon = user["home_lon"] + np.random.normal(0, 0.5)

        loc_deviation_km = _haversine(user["home_lat"], user["home_lon"], lat, lon)

        # Derived behavioural signals
        avg_spend = user["avg_amount"]
        spend_ratio = amount / avg_spend if avg_spend > 0 else 1.0
        is_odd_hour = 1 if hour < 5 or hour > 22 else 0
        failed_attempts = (
            np.random.choice([0, 1, 2, 3, 5], p=[0.1, 0.2, 0.3, 0.25, 0.15])
            if is_fraud else
            np.random.choice([0, 1, 2], p=[0.85, 0.12, 0.03])
        )
        txn_velocity = (
            random.randint(5, 20) if is_fraud else random.randint(1, 5)
        )

        records.append({
            "transaction_id": f"TXN{i:07d}",
            "user_id": uid,
            "timestamp": ts,
            "amount": amount,
            "merchant_type": merchant,
            "hour": hour,
            "day_of_week": ts.weekday(),
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "location_deviation_km": round(loc_deviation_km, 2),
            "avg_user_spend": round(avg_spend, 2),
            "spend_ratio": round(spend_ratio, 4),
            "is_odd_hour": is_odd_hour,
            "failed_attempts": failed_attempts,
            "txn_velocity_today": txn_velocity,
            "is_fraud": int(is_fraud),
        })

    df = pd.DataFrame(records)
    print(f"[simulate] Generated {len(df):,} transactions | "
          f"fraud rate: {df['is_fraud'].mean()*100:.2f}%")
    return df


def _haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    R = 6371
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


if __name__ == "__main__":
    df = simulate_transactions()
    out = "data/transactions.csv"
    df.to_csv(out, index=False)
    print(f"[simulate] Saved → {out}")
