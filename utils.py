"""
utils.py
Shared helpers: logging, config loading, and monitoring utilities.
"""

import os
import json
import logging
from datetime import datetime
from typing import Any


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    log = logging.getLogger(name)
    if not log.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(getattr(logging, level.upper(), logging.INFO))
    return log


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "model_path":      "data/model.pkl",
    "artifacts_path":  "data/artifacts.pkl",
    "data_path":       "data/transactions.csv",
    "ml_threshold":    0.42,
    "n_users":         500,
    "n_transactions":  50_000,
    "fraud_rate":      0.017,
    "val_frac":        0.15,
    "test_frac":       0.15,
}


def load_config(path: str = "config.json") -> dict:
    config = DEFAULT_CONFIG.copy()
    if os.path.exists(path):
        with open(path) as f:
            overrides = json.load(f)
        config.update(overrides)
    return config


def save_config(config: dict, path: str = "config.json"):
    with open(path, "w") as f:
        json.dump(config, f, indent=2)


# ---------------------------------------------------------------------------
# Prediction logger (append to JSONL file)
# ---------------------------------------------------------------------------
class PredictionLogger:
    """Logs every prediction to a JSONL file for monitoring / drift detection."""

    def __init__(self, path: str = "data/predictions.jsonl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path

    def log(self, transaction: dict, decision: dict):
        record = {
            "ts": datetime.utcnow().isoformat(),
            "transaction": transaction,
            "decision": decision,
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def tail(self, n: int = 20) -> list:
        """Return the last n prediction records."""
        try:
            with open(self.path) as f:
                lines = f.readlines()
            return [json.loads(l) for l in lines[-n:]]
        except FileNotFoundError:
            return []


# ---------------------------------------------------------------------------
# Simple drift monitor
# ---------------------------------------------------------------------------
def check_drift(recent_fraud_rate: float,
                baseline_fraud_rate: float = 0.017,
                threshold: float = 0.5) -> dict:
    """
    Naive drift alert: flag if recent fraud rate deviates more than
    `threshold` (relative) from the baseline.
    """
    if baseline_fraud_rate == 0:
        return {"drift_detected": False}
    relative_change = abs(recent_fraud_rate - baseline_fraud_rate) / baseline_fraud_rate
    return {
        "drift_detected": relative_change > threshold,
        "recent_fraud_rate": round(recent_fraud_rate, 4),
        "baseline_fraud_rate": baseline_fraud_rate,
        "relative_change": round(relative_change, 4),
    }
