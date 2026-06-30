"""
Flask web app for the Customer Churn Prediction System.
"""
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "churn_model.pkl")
META_PATH = os.path.join(BASE_DIR, "model", "metadata.json")
DATA_PATH = os.path.join(BASE_DIR, "data", "customer_churn.csv")

app = Flask(__name__)

_model = None
_metadata = None
_df = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "Model not found. Run train_model.py first (the start.bat does this automatically)."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def get_metadata():
    global _metadata
    if _metadata is None:
        with open(META_PATH) as f:
            _metadata = json.load(f)
    return _metadata


def get_data():
    global _df
    if _df is None:
        _df = pd.read_csv(DATA_PATH)
    return _df


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/metadata")
def api_metadata():
    return jsonify(get_metadata())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    meta = get_metadata()
    cols = meta["numeric_features"] + meta["categorical_features"]

    row = {}
    for c in cols:
        val = payload.get(c)
        row[c] = val
    X = pd.DataFrame([row], columns=cols)

    # cast numerics
    for c in meta["numeric_features"]:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    model = get_model()
    proba = float(model.predict_proba(X)[0, 1])
    pred = int(proba >= 0.5)

    if proba >= 0.7:
        risk = "High"
    elif proba >= 0.4:
        risk = "Medium"
    else:
        risk = "Low"

    return jsonify({
        "churn_probability": round(proba, 4),
        "prediction": pred,
        "risk_level": risk,
    })


@app.route("/api/high-risk-customers")
def api_high_risk_customers():
    meta = get_metadata()
    df = get_data().copy()
    model = get_model()
    cols = meta["numeric_features"] + meta["categorical_features"]
    X = df[cols]
    df["churn_probability"] = model.predict_proba(X)[:, 1]
    top = df.sort_values("churn_probability", ascending=False).head(15)
    out = top[[
        "customer_id", "tenure_months", "monthly_charges", "contract_type",
        "satisfaction_score", "num_support_tickets", "churn_probability",
    ]].to_dict(orient="records")
    for r in out:
        r["churn_probability"] = round(r["churn_probability"], 4)
    return jsonify(out)


@app.route("/api/dataset-stats")
def api_dataset_stats():
    df = get_data()
    stats = {
        "total_customers": len(df),
        "churn_rate": round(float(df["churn"].mean()), 4),
        "avg_tenure": round(float(df["tenure_months"].mean()), 1),
        "avg_monthly_charges": round(float(df["monthly_charges"].mean()), 2),
        "churn_by_contract": df.groupby("contract_type")["churn"].mean().round(4).to_dict(),
        "churn_by_internet": df.groupby("internet_service")["churn"].mean().round(4).to_dict(),
        "tenure_distribution": [int(x) for x in pd.cut(
            df["tenure_months"], bins=[0, 12, 24, 36, 48, 60, 72],
            labels=False, include_lowest=True
        ).value_counts().sort_index().tolist()],
    }
    return jsonify(stats)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Customer Churn Prediction System")
    print("  Open your browser at: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(debug=False, host="127.0.0.1", port=5000)
