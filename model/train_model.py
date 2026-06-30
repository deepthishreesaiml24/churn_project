"""
Trains a customer churn prediction model and saves it together with
preprocessing objects and evaluation metrics.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "customer_churn.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")

NUMERIC_FEATURES = [
    "age", "tenure_months", "monthly_charges", "total_charges",
    "num_support_tickets", "satisfaction_score",
]
CATEGORICAL_FEATURES = [
    "gender", "contract_type", "payment_method", "internet_service",
    "tech_support", "online_security", "streaming_tv", "paperless_billing",
]
TARGET = "churn"


def main():
    if not os.path.exists(DATA_PATH):
        from generate_data import generate_data
        df = generate_data()
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3, random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42
        ),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    }

    best_name, best_pipe, best_auc = None, None, -1
    results = {}

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_proba)
        results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": auc,
        }
        print(f"{name}: AUC={auc:.4f}  Acc={results[name]['accuracy']:.4f}  "
              f"Prec={results[name]['precision']:.4f}  Rec={results[name]['recall']:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipe = pipe

    print(f"\nBest model: {best_name} (AUC={best_auc:.4f})")

    y_pred_best = best_pipe.predict(X_test)
    y_proba_best = best_pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred_best).tolist()
    fpr, tpr, _ = roc_curve(y_test, y_proba_best)
    roc_points = list(zip(
        [round(float(f), 4) for f in fpr[::max(1, len(fpr)//50)]],
        [round(float(t), 4) for t in tpr[::max(1, len(tpr)//50)]],
    ))

    # Feature importance (RandomForest / GradientBoosting only)
    feature_importance = []
    try:
        ohe = best_pipe.named_steps["preprocessor"].named_transformers_["cat"]
        cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
        all_names = NUMERIC_FEATURES + cat_names
        importances = best_pipe.named_steps["classifier"].feature_importances_
        pairs = sorted(zip(all_names, importances), key=lambda x: -x[1])[:10]
        feature_importance = [{"feature": n, "importance": round(float(v), 4)} for n, v in pairs]
    except AttributeError:
        coefs = best_pipe.named_steps["classifier"].coef_[0]
        ohe = best_pipe.named_steps["preprocessor"].named_transformers_["cat"]
        cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
        all_names = NUMERIC_FEATURES + cat_names
        pairs = sorted(zip(all_names, np.abs(coefs)), key=lambda x: -x[1])[:10]
        feature_importance = [{"feature": n, "importance": round(float(v), 4)} for n, v in pairs]

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_pipe, os.path.join(MODEL_DIR, "churn_model.pkl"))

    metadata = {
        "best_model": best_name,
        "results": results,
        "confusion_matrix": cm,
        "roc_curve": roc_points,
        "feature_importance": feature_importance,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "churn_rate": float(y.mean()),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved model -> {os.path.join(MODEL_DIR, 'churn_model.pkl')}")
    print(f"Saved metadata -> {os.path.join(MODEL_DIR, 'metadata.json')}")


if __name__ == "__main__":
    main()
