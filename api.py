"""
api.py
Flask REST API for real-time fraud prediction.

Endpoints:
  POST /predict          — score a single transaction
  POST /predict/batch    — score a list of transactions
  GET  /health           — service health check
  GET  /model/info       — model metadata

Run:
  python api.py
  python api.py --port 8080

Example curl:
  curl -X POST http://localhost:5000/predict \
    -H "Content-Type: application/json" \
    -d '{"amount":7800,"merchant_type":"wire_transfer","hour":2,
         "day_of_week":6,"location_deviation_km":3200,
         "avg_user_spend":95,"spend_ratio":82,"is_odd_hour":1,
         "failed_attempts":4,"txn_velocity_today":12}'
"""

import os
import json
import time
import argparse
from datetime import datetime

try:
    from flask import Flask, request, jsonify
    _HAS_FLASK = True
except ImportError:
    _HAS_FLASK = False

from model import load_model
from feature_engineering import load_artifacts, engineer_features
from rules import apply_rules, hybrid_decision
import pandas as pd

# ---------------------------------------------------------------------------
# Globals — loaded once at startup
# ---------------------------------------------------------------------------
MODEL_PATH     = os.environ.get("MODEL_PATH",     "data/model.pkl")
ARTIFACTS_PATH = os.environ.get("ARTIFACTS_PATH", "data/artifacts.pkl")

_clf          = None
_scaler       = None
_feature_cols = None


def _load_resources():
    global _clf, _scaler, _feature_cols
    _clf                    = load_model(MODEL_PATH)
    _scaler, _feature_cols  = load_artifacts(ARTIFACTS_PATH)
    print(f"[api] Model and artifacts loaded from {MODEL_PATH}")


def _score(txn: dict) -> dict:
    """Internal scoring function — reused by both endpoints."""
    df = pd.DataFrame([txn])
    df = engineer_features(df)
    dummies = pd.get_dummies(df["merchant_type"], prefix="merchant")
    df = pd.concat([df, dummies], axis=1)
    X = df.reindex(columns=_feature_cols, fill_value=0).astype(float)
    X_scaled = pd.DataFrame(_scaler.transform(X), columns=_feature_cols)
    prob = float(_clf.predict_proba(X_scaled)[0, 1])
    rule_result = apply_rules(txn)
    return hybrid_decision(prob, rule_result)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def create_app():
    if not _HAS_FLASK:
        raise RuntimeError("Flask is not installed. Run: pip install flask")

    app = Flask(__name__)
    _load_resources()
    start_time = datetime.utcnow()

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "uptime_seconds": int((datetime.utcnow() - start_time).total_seconds()),
            "model_path": MODEL_PATH,
        })

    @app.route("/model/info", methods=["GET"])
    def model_info():
        return jsonify({
            "model_type": type(_clf).__name__,
            "n_features": len(_feature_cols),
            "features": _feature_cols,
            "decision_threshold": 0.42,
        })

    @app.route("/predict", methods=["POST"])
    def predict():
        data = request.get_json(force=True, silent=True)
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400

        required = ["amount", "merchant_type", "hour"]
        missing  = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 422

        t0     = time.perf_counter()
        result = _score(data)
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        result["timestamp"]  = datetime.utcnow().isoformat() + "Z"

        status = 200
        return jsonify(result), status

    @app.route("/predict/batch", methods=["POST"])
    def predict_batch():
        data = request.get_json(force=True, silent=True)
        if not isinstance(data, list):
            return jsonify({"error": "Body must be a JSON array of transactions"}), 400

        results = []
        for i, txn in enumerate(data):
            try:
                r = _score(txn)
                r["index"] = i
                results.append(r)
            except Exception as e:
                results.append({"index": i, "error": str(e)})

        return jsonify({"count": len(results), "results": results}), 200

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud detection API")
    parser.add_argument("--port",  type=int,  default=5000)
    parser.add_argument("--host",  type=str,  default="0.0.0.0")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    app = create_app()
    print(f"[api] Starting on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)
