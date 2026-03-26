"""
model.py
Defines the fraud detection models and a simple model registry.
"""

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import pickle
import os


MODELS = {
    "logistic_regression": LogisticRegression(
        C=0.5,
        class_weight="balanced",
        max_iter=500,
        random_state=42,
        solver="lbfgs",
    ),
    "decision_tree": DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=42,
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    ),
    "gradient_boosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=5,
        subsample=0.8,
        random_state=42,
    ),
}


def get_model(name: str):
    """Return an unfitted sklearn estimator by name."""
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODELS)}")
    return MODELS[name]


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[model] Saved → {path}")


def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)
